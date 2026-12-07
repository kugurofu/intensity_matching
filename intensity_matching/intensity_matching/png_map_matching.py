# rclpy (ROS 2のpythonクライアント)の機能を使えるようにします。
import rclpy
# rclpy (ROS 2のpythonクライアント)の機能のうちNodeを簡単に使えるようにします。こう書いていない場合、Nodeではなくrclpy.node.Nodeと書く必要があります。
from rclpy.node import Node
import std_msgs.msg as std_msgs
import nav_msgs.msg as nav_msgs
import sensor_msgs.msg as sensor_msgs
import numpy as np
import math
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
import yaml
import os
import time
import geometry_msgs.msg as geometry_msgs
import glob
import cv2
from std_msgs.msg import Int8MultiArray
from nav_msgs.msg import OccupancyGrid
from cv_bridge import CvBridge
import transforms3d
from geometry_msgs.msg import Quaternion
from geometry_msgs.msg import TransformStamped
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.time import Time
from rclpy.action import ActionClient
from my_msgs.action import StopFlag  # Actionメッセージのインポート
from sensor_msgs.msg import Image
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import PointStamped

# C++と同じく、Node型を継承します。
class WaypointManagerMaprun(Node):
    # コンストラクタです、PcdRotationクラスのインスタンスを作成する際に呼び出されます。
    def __init__(self):
        # 継承元のクラスを初期化します。
        super().__init__('waypoint_manager_maprun_node')
        
        qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth = 1
        )
        
        qos_profile_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth = 1
        )
        
        map_qos_profile_sub = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth = 1
        )
        
        qos_profile_sub10 = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth = 10
        )

        # set parameter (launch can change this parameter)
        self.declare_parameter('folder_path', '~/ros2_ws/src/map/nakaniwa_0728')
        self.declare_parameter('waypoint_start_index', 0)  # start waypoint number
        
        # define parameter
        folder_path = self.get_parameter('folder_path').get_parameter_value().string_value
        self.waypoint_start_index = self.get_parameter('waypoint_start_index').get_parameter_value().integer_value

        # Subscriptionを作成。
        self.subscription = self.create_subscription(nav_msgs.Odometry,'/odom/combine', self.get_odom, qos_profile_sub)
        #self.subscription = self.create_subscription(nav_msgs.Odometry,'/odom_fast', self.get_odom, qos_profile_sub)
        self.subscription = self.create_subscription(nav_msgs.Odometry,'/fusion/odom_gnss_match', self.get_ekf_odom, qos_profile_sub)
        self.subscription = self.create_subscription(Image,'/rgb_reflect_map_local', self.get_local_height_map, qos_profile_sub)
        self.goal_sub = self.create_subscription(geometry_msgs.PoseStamped, '/goal_pose', self.goal_pose_callback, qos_profile)
        self.skip_matching_stop_sub = self.create_subscription(std_msgs.Int32,'/skip_matching_stop',self.skip_matching_stop_callback, qos_profile_sub)
        self.bridge = CvBridge()
        #self.subscription = self.create_subscription(Image,'/local_height_map',self.get_local_height_map,qos_profile_sub)
        self.subscription  # 警告を回避するために設置されているだけです。削除しても挙動はかわりません。
        
        # タイマーを0.1秒（100ミリ秒）ごとに呼び出す
        self.timer1 = self.create_timer(0.1, self.waypoint_manager)
        
        # Publisherを作成
        self.current_waypoint_publisher = self.create_publisher(geometry_msgs.PoseArray, 'current_waypoint', qos_profile) #set publish pcd topic name
        self.waypoint_number_pub = self.create_publisher(std_msgs.Int32, 'waypoint_number', qos_profile)
        self.scoremap_ground_publisher = self.create_publisher(OccupancyGrid, 'scoremap_ground', map_qos_profile_sub)
        self.scoremap_mid_publisher = self.create_publisher(OccupancyGrid, 'scoremap_mid', map_qos_profile_sub)
        self.scoremap_high_publisher = self.create_publisher(OccupancyGrid, 'scoremap_high', map_qos_profile_sub)
        #self.map_match_result_publisher = self.create_publisher(sensor_msgs.Image, 'reflect_map_match_result', map_qos_profile_sub)
        # Marker publisher
        self.marker_pub = self.create_publisher(Marker, 'waypoint_markers', qos_profile)
        self.label_marker_pub = self.create_publisher(MarkerArray, 'waypoint_labels', qos_profile)
        self.odom_ref_slam_publisher = self.create_publisher(nav_msgs.Odometry, 'odom_ref_slam', qos_profile)
        self.waypoint_path_publisher = self.create_publisher(nav_msgs.Path, 'waypoint_path', qos_profile) 
        self.map_obs_publisher = self.create_publisher(sensor_msgs.PointCloud2, 'map_obs', qos_profile) 
        self.stop_global_pub = self.create_publisher(PointStamped, "/stop_global_position", qos_profile)
        self.stop_marker_pub = self.create_publisher(Marker, "/stop_global_marker", qos_profile)
        self.skip_path_stop_pub = self.create_publisher(std_msgs.Int32, '/skip_path_stop', qos_profile)
        self.match_success_pub = self.create_publisher(std_msgs.Int32, '/match_flag', qos_profile)
        self.fused_pub = self.create_publisher(nav_msgs.Odometry, '/odom_ekf_match', qos_profile)
        self.fused_msg = nav_msgs.Odometry()

        self.timer2 = self.create_timer(0.1, self.publish_fused_value)
        
        #パラメータ
        #waypoint init
        self.current_waypoint = self.waypoint_start_index # init 0
        self.stop_flag = 0
        self.waypoint_range = 4.5 # waypoint range
        self.waypoint_range_list = np.array([
            [23, 1.5],
            [24, 1.5],
            [25, 1.5],
            [36, 4.5],
            [60, 1.5],
            [61, 1.5],
            [68, 1.5],
            [74, 1.5],
            [92, 1.5],
            [97, 1.5],
            [114, 1.5],
            [115, 1.5],
            [128, 1.5],
            [143, 1.5],
            [144, 1.5],
            [195, 1.5],
            [197, 1.5],
            [198, 1.5],
            [199, 1.5],
            [200, 1.5],
            [241, 1.5],
            [278, 1.5],
            [279, 1.5],
            [280, 1.5],
            [304, 1.5],
            [305, 4.5],
            [354, 4.5],
            [357, 1.5],
            [358, 1.5],
            [378, 1.5],
            [395, 3.5],
            [412, 1.5],
            [417, 1.5],
            [433, 1.5],
            [434, 1.5],
            [440, 1.5],
            [458, 1.5],
        ])
        self.waypoint_offset = {
            0: [-1.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            1: [-1.5, 0.0],   # waypoint_number 2だけX方向に+2 m
            2: [-1.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            3: [-1.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            4: [-1.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            36: [0.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            41: [1.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            42: [1.0, 0.0],   # waypoint_number 2だけX方向に+2 m
            68: [0.0, -2.0],  # waypoint_number 14だけy方向に-2 m
            74: [0.0, -2.0],  # waypoint_number 14だけy方向に-2 m
            92: [0.0, -2.0],  # waypoint_number 14だけy方向に-2 m
            97: [0.0, -2.0],  # waypoint_number 14だけy方向に-2 m
            128: [0.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            129: [0.0, 1.0],  # waypoint_number 14だけy方向に-2 m
            143: [2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            144: [2.0, -0.5],  # waypoint_number 14だけy方向に-2 m
            145: [0.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            146: [0.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            147: [0.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            148: [-1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            149: [-2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            150: [-4.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            151: [-2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            155: [0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            156: [1.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            158: [1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            161: [2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            162: [1.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            163: [0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            164: [0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            165: [-0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            167: [-0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            169: [1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            170: [2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            241: [0.0, -1.0],  # waypoint_number 14だけy方向に-2 m
            262: [-1.5, -1.0],  # waypoint_number 14だけy方向に-2 m
            305: [0.0, 2.0],  # waypoint_number 14だけy方向に-2 m
            337: [0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            338: [-1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            339: [1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            340: [2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            341: [0.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            343: [-1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            344: [-0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            347: [-1.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            348: [-1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            349: [0.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            351: [-2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            352: [-1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            353: [0.5, 0.0],  # waypoint_number 14だけy方向に-2 m
            354: [1.5, 3.0],  # waypoint_number 14だけy方向に-2 m
            378: [-2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            395: [-3.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            396: [-2.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            412: [0.0, 1.5],  # waypoint_number 14だけy方向に-2 m
            439: [1.0, 0.0],  # waypoint_number 14だけy方向に-2 m
            440: [0.0, 1.5],  # waypoint_number 14だけy方向に-2 m
            458: [0.0,-7.0],  # Goal
        }
        
        #positon init odom
        self.position_x = 0.0 #[m]
        self.position_y = 0.0 #[m]
        self.position_z = 0.0 #[m]
        self.theta_x = 0.0 #[deg]
        self.theta_y = 0.0 #[deg]
        self.theta_z = 0.0 #[deg]
        
        #positon init ekf
        self.ekf_position_x = 0.0 #[m]
        self.ekf_position_y = 0.0 #[m]
        self.ekf_position_z = 0.0 #[m]
        self.ekf_theta_x = 0.0 #[deg]
        self.ekf_theta_y = 0.0 #[deg]
        self.ekf_theta_z = 0.0 #[deg]
        self.ekf_orientation_z = 0.0
        self.ekf_orientation_w = 1.0
        
        #match init
        self.odom_x_buff = 0.0
        self.odom_y_buff = 0.0
        self.ref_slam_x_buff = 0.0
        self.ref_slam_y_buff = 0.0
        self.ref_slam_diff = [0.0,0.0,0.0]
        
        self.match_buff = [0.0, 0.0, 0.0]
        self.set_waypoint = [0.0, 0.0, 0.0]
        
        self.wpxy_match_x = 0.0
        self.wpxy_match_y = 0.0

        self.last_match_x = 0.0
        self.last_match_y = 0.0

        self.last_ekf_match_x = 0.0
        self.last_ekf_match_y = 0.0
        # マッチング位置をオドメトリで追従させるための変数
        self.ref_slam_track_initialized = False
        self.ref_slam_track_x = 0.0
        self.ref_slam_track_y = 0.0
        # 最後に位置補正へ反映したオドメトリ位置
        self.ref_slam_odom_x = 0.0
        self.ref_slam_odom_y = 0.0

        self.match_per_threshold = 0.4 # use fusion match percentage 0.6 ground / rgb 0,35
        self.match_flag = 0
        self.match_dist = 1.5 # matching dist
        self.odom_error_threshold = 0.5
        
        #image angle
        self.angle_offset = 0

        # tf
        self.t = TransformStamped()
        self.ekf_publish_TF = False
        
        ## ekf
        self.GTheta = None
        self.GTheta0 = None
        #self.GPSthetayaw0 = 0
        #self.DGPStheta = 0
        self.w = None
        self.Q = None  # Process noise covariance
        self.H = None
        self.R = None
        self.R1 = 0.05**2  # High frequency sensor noise covariance
        self.R2 = 0.05**2  # Low frequency sensor noise covariance
        #self.R3 = 0  # High frequency sensor(heading)
        #self.R4 = 0  # Low frequency sensor(heading)
        self.P = None  # Initial covariance
        self.XX = None
        self.prev_time = None
        self.prev_pos = None
        self.Speed = 0
        self.SmpTime = 0.1
        self.GpsXY = None
        #self.GPS_conut = 0
        #self.GOffset = 0
        #self.offsetyaw = 0
        #self.combineyaw = 0
        self.robot_yaw = 0
        self.combyaw = 0
        self.robot_orientationz = 0
        self.robot_orientationw = 0
        #self.Number_of_satellites = 0
        self.kalf_speed_param = 1.0
        
        ### gps position init #########
        self.start_position_init_x = 0.0 #[m]
        self.start_position_init_y = 0.0#4.2 #[m]

        # odomの急激な位置変化を検出するための変数
        self.last_odom_raw_pos = None
        # 1回の更新で許容する最大移動距離 [m]
        self.max_odom_jump = 4.0

        map_base_name = "waypoint_map_rgb"
        self.folder_path = os.path.expanduser(folder_path)

        # pngファイルを探索
        png_files = glob.glob(os.path.join(self.folder_path, '*.png'))
        png_file_count = len(png_files)
        map_file_path = os.path.join(self.folder_path, map_base_name)
        global_height_maps = []
        map_resolution = []
        map_origin = []
        map_occupied_thresh = []
        map_free_thresh = []
        reflect_map_obs_matrices = []
        for map_number in range(png_file_count):
            map_number_str = str(map_number).zfill(3)
            png_filename = os.path.join(self.folder_path, f'{map_file_path}_{map_number_str}.png')
            print(f"png_filename: {png_filename}")
            global_height_map = cv2.imread(png_filename, cv2.IMREAD_COLOR)
            if global_height_map is None:
                print(f"failed load: {png_filename}")
                continue
            global_height_maps.append(global_height_map)
            yaml_filename = os.path.join(self.folder_path, f'{map_file_path}_{map_number_str}.yaml')
            with open(yaml_filename, 'r') as yaml_file:
                map_yaml_data = yaml.safe_load(yaml_file)
            #load jpeg
            jpeg_filename = os.path.join(self.folder_path, f'{map_file_path}_{map_number_str}' + ".jpeg")
            reflect_map_obs = cv2.imread(jpeg_filename)
            #red_judge1 = reflect_map_obs[:,:,0] < 100
            #red_judge2 = reflect_map_obs[:,:,2] > 200
            white = (
                (reflect_map_obs[:, :, 0] > 200) &  # B
                (reflect_map_obs[:, :, 1] > 200) &  # G
                (reflect_map_obs[:, :, 2] > 200)    # R
            )
            #reflect_map_obs_data = red_judge1 * red_judge2 * 100
            reflect_map_obs_data = white.astype(np.uint8) * 100
            reflect_map_obs_matrices.append(reflect_map_obs_data)
            map_resolution.append(map_yaml_data['resolution'])
            map_origin.append(map_yaml_data['origin'])
            map_occupied_thresh.append(map_yaml_data['occupied_thresh'])
            map_free_thresh.append(map_yaml_data['free_thresh'])
        self.global_height_maps = np.stack(global_height_maps)
        self.global_reflect_map_resolution = np.stack(map_resolution)
        self.global_reflect_map_origin = np.stack(map_origin)
        self.global_reflect_map_occupied_thresh = np.stack(map_occupied_thresh)
        self.global_reflect_map_free_thresh = np.stack(map_free_thresh)
        self.reflect_map_obs_matrices = np.stack(reflect_map_obs_matrices)
        wp_x = []
        wp_y = []
        wp_z = []
        for wp_number in range(self.global_height_maps.shape[0]):
            x_offset = (len(self.global_height_maps[wp_number][0]) * self.global_reflect_map_resolution[0]) / 2
            y_offset = (len(self.global_height_maps[wp_number][1]) * self.global_reflect_map_resolution[0]) / 2
            x = (self.global_reflect_map_origin[wp_number][0] + x_offset)
            y = (self.global_reflect_map_origin[wp_number][1] + y_offset)
            z = self.global_reflect_map_origin[wp_number][2]
            # waypointごとの追加オフセット
            if wp_number in self.waypoint_offset:
                x += self.waypoint_offset[wp_number][0]
                y += self.waypoint_offset[wp_number][1]
            wp_x.append(x)
            wp_y.append(y)
            wp_z.append(z)
        self.waypoints = np.array([wp_x, wp_y, wp_z])
        print(f"self.waypoints ={self.waypoints}")
        
        #self.global_reflect_map_pgm = np.stack(global_reflect_map_pgms)
        #self.global_reflect_map_resolution = np.stack(map_resolution)
        #self.global_reflect_map_origin = np.stack(map_origin)
        #self.global_reflect_map_occupied_thresh = np.stack(map_occupied_thresh)
        #self.global_reflect_map_free_thresh = np.stack(map_free_thresh)
        #self.reflect_map_obs_matrices = np.stack(reflect_map_obs_matrices)
        
        self.action_client = ActionClient(self, StopFlag, 'stop_flag')  # ActionClientの設定
        self.action_sent = False  # アクションが送信されたかを追跡
        self.stop = False # stopするかの変数(True=stop, False=go)
        self.is_initialized = False

        self.stop_xy = np.array([ 
            #xmin,   xmax,  ymin,  ymax, yaw, waypoint
            [-12.0,  12.0,   0.0,   1.0, -88,  68], # test1
            [-12.0,  12.0,   0.0,  0.75, -95,  74], # test2
            [-12.0,  12.0,   0.0,   1.5, -95,  92], # test2
            [-12.0,  12.0,   0.0,   3.5, -95,  97], # test2
            [ -3.0,  -1.5,  -1.0,   4.0,  -5, 128], # test2
            [ -1.0,   1.0, -12.0,  12.0,  -5, 143], # test2
            [  0.0,   2.0, -12.0,  12.0, -95, 144], # test2 [ -1.0,   1.0, -12.0,  12.0, -95, 144],
            [ 1.25,   5.0,  -2.0,  12.0, 177, 198], # test2
            [ -4.6,  -3.5, -12.0,  12.0,  -2, 306], # test2 [ -2.5,  12.0,  -1.0,  12.0,  -2, 305], # test2
            [-12.0,  12.0,  -1.8,   1.0,  96, 354], # test2 [-12.0,  12.0,   1.0,   3.0,  96, 354],
            [ -2.0,   0.0,  -5.5,  -4.0,  89, 358], # test2 [ -2.0,   0.0,  -6.0,  -4.0,  89, 358],
            [  0.0,   2.0, -12.0,  12.0, 179, 378], # test2 [  1.0,   3.0, -12.0,  12.0, 179, 378],
            [-12.0,  12.0,  -2.0,  -0.5,  85, 412], # test2 [-12.0,  12.0,  -3.5,  -1.5,  85, 412],
            [-12.0,  12.0,  -3.5,  -2.0,  85, 417], # test2 [-12.0,  12.0,  -5.0,  -3.0,  85, 417],
            [-12.0,  12.0,  -4.5,  -3.5,  64, 434], # test2 [ -2.0,   0.0,  -6.0,  -3.5,  64, 434],
            [  999,   999,   999,   999, 102, 440], # test2 [-12.0,  12.0,  -2.0,  -1.0, 102, 440],
            [  999,   999,   999,   999,   0, 999] ]) #
        self.stop_num = 0;
        self.waypoints_local_set = 0
        self.last_matching_waypoint = self.current_waypoint
        self.relocalization_mode = False
        self.right_half_exclude_waypoints = {155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 336, 337, 338, 339, 340, 341, 342, 343, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354}
        # 相手側にスキップ通知を送信済みの停止地点
        self.notified_stop_wps = set()
        # 相手側からスキップ通知を受信済みの停止地点
        self.skipped_stop_wps = set()
        self.get_logger().info('!!!!!!!!!!!!!!!!!!!!!!!!!! START !!!!!!!!!!!!!!!!!!!!!!!!!!')
    
    def reset_tf_buffer(self): 
        # キャッシュのクリアとして、Bufferのインスタンスを再作成 
        self.br = tf2_ros.TransformBroadcaster(self) 
        self.get_logger().info('TransformBroadcaster has been reset')
    
    def skip_matching_stop_callback(self, msg):
        stop_wp = int(msg.data)
        # 同じ通知をすでに処理している場合は無視
        if stop_wp in self.skipped_stop_wps:
            return
        # 現在の停止条件が存在するか確認
        if self.stop_num >= len(self.stop_xy) - 1:
            return

        current_stop_wp = int(self.stop_xy[self.stop_num, 5])

        # 現在の停止条件と通知されたWPが一致する場合だけスキップ
        if current_stop_wp == stop_wp:
            self.skipped_stop_wps.add(stop_wp)
            self.stop_num += 1
            # 現在のwaypointが停止対象と一致する場合だけ次へ進める
            if self.current_waypoint == stop_wp:
                self.current_waypoint += 1
                self.get_logger().info(f'Waypoint advanced: {stop_wp} -> {self.current_waypoint}')
            self.get_logger().info(f'Skip matching stop: wp={stop_wp}, 'f'next_stop_wp={int(self.stop_xy[self.stop_num, 5])}')
        else:
            self.get_logger().warning(f'Skip request ignored: requested_wp={stop_wp}, 'f'current_stop_wp={current_stop_wp}')
    
    def goal_pose_callback(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z
        qz = msg.pose.orientation.z
        qw = msg.pose.orientation.w

        xyz = np.vstack((x, y, z))
        waypoint_range = np.vstack((self.waypoint_range, 0.0, 0.0))
        yaw = self.orientation_to_yaw(qz, qw) * 180 / math.pi
        xyz_range, _ = rotation_xyz(waypoint_range, 0, 0, yaw)
        next_x = xyz[0] + xyz_range[0]
        next_y = xyz[1] + xyz_range[1]
        next_z = xyz[2] + xyz_range[2]
        next_xyz = np.vstack((next_x,next_y,next_z))
        
        if self.waypoints_local_set == 0:
            self.current_waypoint = 0;
            self.waypoints = xyz;
            self.waypoints_local_set = 1;
        else:
            self.waypoints = np.insert(self.waypoints, len(self.waypoints[0,:]), xyz.T, axis=1)

        #full_waypoints = np.concatenate([self.xy_points], axis=0)
        #self.waypoints_array = full_waypoints.T
        self.current_waypoint = self.waypoint_start_index
        self.get_logger().info(f"Start index set: {self.current_waypoint}")

        # waypointが確定したのでmarkerを表示
        self.waypoints_ready = True
        self.publish_waypoint_markers()
        
        self.get_logger().info(f"Received goal: x={x:.3f}, y={y:.3f}, yaw={yaw:.3f} deg")    
        self.get_logger().info(f"self.waypoints_array:{self.waypoints}")    
        self.get_logger().info(f"xyz_range:{xyz_range}")    
    
    def orientation_to_yaw(self, z, w):
        yaw = np.arctan2(2.0 * (w * z), 1.0 - 2.0 * (z ** 2))
        return yaw

    def get_local_height_map(self, msg):
        t_stamp = msg.header.stamp
        reflect_map_local_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        position_z = self.position_z
        theta_x = self.theta_x
        theta_y = self.theta_y
        theta_z = self.theta_z
        position_x=self.position_x; 
        position_y=self.position_y; 
        ekf_theta_z=self.theta_z;
        ekf_match_position_x = self.fused_msg.pose.pose.position.x
        ekf_match_position_y = self.fused_msg.pose.pose.position.y  
        #self.get_logger().info(f"[matching start] x={self.position_x:.3f}, "f"y={self.position_y:.3f}") 
        #ekf_match_position_x = position_x
        #ekf_match_position_y = position_y

        # ==========================================================
        # local map crop
        # ==========================================================
        reflect_map_local_raw = crop_center(reflect_map_local_raw, 400, 400)
        reflect_map_local_raw = np.clip(reflect_map_local_raw, 0, 255).astype(np.uint8)

        # ==========================================================
        # global map
        # ==========================================================
        global_map_rgb = self.global_height_maps[self.current_waypoint]
        global_map_rgb = np.clip(global_map_rgb, 0, 255).astype(np.uint8)
        x_offset = (len(global_map_rgb[0]) * self.global_reflect_map_resolution[0]) / 2
        y_offset = (len(global_map_rgb[1]) * self.global_reflect_map_resolution[0]) / 2
        map_x = (self.global_reflect_map_origin[self.current_waypoint][0] + x_offset)
        map_y = (self.global_reflect_map_origin[self.current_waypoint][1] + y_offset)
        position_map = np.array([map_x, map_y, 0.0])
        MAP_RANGE_GL = x_offset
        map_ground_pixel = float(1.0 / self.global_reflect_map_resolution[self.current_waypoint])
        MAP_RANGE = (reflect_map_local_raw.shape[1] / map_ground_pixel) / 2.0

        # ==========================================================
        # multi layer matching
        # ==========================================================
        # global RGB layer
        global_rgb = global_map_rgb
        global_ground, global_mid, global_high = self.extract_layer_maps(global_rgb)

        # local RGB layer
        local_ground_raw, _, _ = self.extract_layer_maps(reflect_map_local_raw)
        
        # preprocess
        global_ground = self.preprocess_layer(global_ground)
        global_mid    = self.preprocess_layer(global_mid)
        global_high   = self.preprocess_layer(global_high)
        local_ground_raw = self.preprocess_layer(local_ground_raw)
        
        # ==========================================================
        # coarse matching (without rotation)
        # ==========================================================
        coarse_result = cv2.matchTemplate(global_ground.astype(np.uint8), local_ground_raw.astype(np.uint8), cv2.TM_CCOEFF_NORMED) # ground main
        #coarse_result = cv2.matchTemplate(global_rgb.astype(np.uint8), reflect_map_local_raw.astype(np.uint8), cv2.TM_CCOEFF_NORMED) # rgb main
        _, coarse_max_val, _, coarse_max_loc = cv2.minMaxLoc(coarse_result)
        #print(f"coarse_max_val = {coarse_max_val}")

        # ==========================================================
        # crop matched region from global map
        # ==========================================================
        h, w = reflect_map_local_raw.shape[:2]
        crop_x = coarse_max_loc[0]
        crop_y = coarse_max_loc[1]
        global_crop = global_map_rgb[crop_y:crop_y+h, crop_x:crop_x+w]
        global_ground_crop = global_ground[crop_y:crop_y+h, crop_x:crop_x+w]

        # サイズ不一致回避
        if (global_crop.shape[0] != h or global_crop.shape[1] != w):
            #print("global_crop size mismatch")
            return

        # ==========================================================
        # angle estimation using cropped map
        # ==========================================================
        best_angle, best_score = self.find_best_rotation_angle(local_ground_raw, global_ground_crop, angle_range=5, step=0.5)
        #best_angle, dx, dy, best_score = self.estimate_affine_ecc(local_ground_raw, global_ground_crop) # ground main
        #best_angle, dx, dy, best_score = self.estimate_affine_ecc(reflect_map_local_raw, global_crop) # rgb main
        #best_angle = 0 # test
        #self.angle_offset = best_angle
        #print(f"best_angle = {best_angle}")
        #print(f"best_score = {best_score}")
    
        # ==========================================================
        # rotate local map
        # ==========================================================
        reflect_map_local = self.rotate_image(reflect_map_local_raw, best_angle)
        local_ground, local_mid, local_high = self.extract_layer_maps(reflect_map_local)
        local_ground = self.preprocess_layer(local_ground)
        local_mid = self.preprocess_layer(local_mid)
        local_high = self.preprocess_layer(local_high)

        # ==========================================================
        # coarse matching by ground layer
        # ==========================================================
        #candidates = self.get_topk_template_matches(global_ground, local_ground, map_ground_pixel, MAP_RANGE_GL, MAP_RANGE, position_map, top_k=5) # ground main
        #candidates = self.get_topk_template_matches(global_rgb, reflect_map_local, map_ground_pixel, MAP_RANGE_GL, MAP_RANGE, position_map, top_k=5) # rgb main
        candidates = self.get_topk_template_matches_multilayer(global_ground, global_mid, global_high, local_ground, local_mid, local_high, map_ground_pixel, MAP_RANGE_GL, MAP_RANGE, position_map, top_k=5) # triple main

        # ==========================================================
        # verify using upper layers
        # ==========================================================
        #best_candidate = self.verify_candidates_multi_layer(candidates, global_ground, global_mid, global_high, local_mid, local_high, map_ground_pixel, MAP_RANGE_GL, MAP_RANGE, position_map)
        #best_candidate = self.verify_candidates_multi_layer(candidates, global_ground, global_mid, global_high, local_ground, local_mid, local_high, map_ground_pixel, MAP_RANGE_GL, MAP_RANGE, position_map) # triple main
        #best_candidate = candidates[0] # no use
        best_candidate = self.verify_candidates_multi_layer(candidates) # triple main

        #self.get_logger().info(f"[matching end] x={self.position_x:.3f}, "f"y={self.position_y:.3f}") 

        current_position_x = self.position_x
        current_position_y = self.position_y

        # ==========================================================
        # final result
        # ==========================================================
        if best_candidate is not None:
            ref_slam_x = best_candidate["x"]
            ref_slam_y = best_candidate["y"]
            ekf_delta_x = current_position_x - position_x
            ekf_delta_y = current_position_y - position_y
            #ref_slam_x += dx / map_ground_pixel # ECC
            #ref_slam_y -= dy / map_ground_pixel # ECC
            #self.get_logger().info(f"ekf_delta: ekf_delta_x={ekf_delta_x:.3f}, ekf_delta_y={ekf_delta_y:.3f}")
            ref_slam_x += ekf_delta_x
            ref_slam_y += ekf_delta_y
            ref_slam_xyz = np.array([ref_slam_x, ref_slam_y, 0.0])
            self.relocalization_mode = False

            ################### STOP ###################
            if self.stop_num < len(self.stop_xy):
                stop_waypoint = int(self.stop_xy[self.stop_num, 5])
                local_x = best_candidate["local_x"]
                local_y = best_candidate["local_y"]
                #self.get_logger().info(f"stop match: local_x={local_x:.3f}, local_y={local_y:.3f}")
                if self.current_waypoint == stop_waypoint:
                    if ((self.stop_xy[self.stop_num,0] < local_x) and (local_x < self.stop_xy[self.stop_num,1]) and (self.stop_xy[self.stop_num,2] < local_y) and (local_y < self.stop_xy[self.stop_num,3])):
                        self.stop = True
                        target_yaw = int(self.stop_xy[self.stop_num, 4])
                        # 停止したGlobal座標を取得(debug)
                        global_x = self.ekf_position_x
                        global_y = self.ekf_position_y
                        self.get_logger().info(f"STOP! waypoint={self.current_waypoint}, "f"stop_num={self.stop_num},"f"global_x={global_x:.3f},"f"global_y={global_y:.3f}")
                        self.get_logger().info(f"""
                            STOP DEBUG
                            current_waypoint = {self.current_waypoint}
                            waypoint_x = {self.waypoints[0, self.current_waypoint]:.3f}
                            waypoint_y = {self.waypoints[1, self.current_waypoint]:.3f}

                            local_x = {local_x:.3f}
                            local_y = {local_y:.3f}

                            match_x = {best_candidate["x"]:.3f}
                            match_y = {best_candidate["y"]:.3f}

                            robot_x = {self.fused_msg.pose.pose.position.x:.3f}
                            robot_y = {self.fused_msg.pose.pose.position.y:.3f}

                            stop_xmin = {self.stop_xy[self.stop_num,0]:.3f}
                            stop_xmax = {self.stop_xy[self.stop_num,1]:.3f}
                            """
                        )
                        stop_wp = int(self.stop_xy[self.stop_num, 5])
                        # 今回の停止地点について、相手側への通知が未送信なら通知
                        if stop_wp not in self.notified_stop_wps:
                            stop_wp_msg = std_msgs.Int32()
                            stop_wp_msg.data = stop_wp
                            self.skip_path_stop_pub.publish(stop_wp_msg)
                            self.notified_stop_wps.add(stop_wp)
                        self.publish_stop_position(global_x, global_y)
                        self.send_action_request(target_yaw)
                        # 次のwaypointへ
                        self.current_waypoint += 1
                        # 次の停止条件へ
                        self.stop_num += 1
            match_percentage = best_candidate["score"] # score / total_score
        else:
            ref_slam_xyz = [None, None, None]
            match_percentage = 0.0
        self.get_logger().info(f"match_percentage: {match_percentage}")

        # ==========================================================
        # no match
        # ==========================================================
        if ref_slam_xyz[0] is None:
            ref_slam_x = ekf_match_position_x
            ref_slam_y = ekf_match_position_y
            ref_slam_xyz = np.array([ref_slam_x, ref_slam_y, 0.0])
            map_obs_set = 1
        else:
            ref_slam_x = ref_slam_xyz[0]
            ref_slam_y = ref_slam_xyz[1]
            map_obs_set = 0
        self.ref_slam_x_buff = ref_slam_x
        self.ref_slam_y_buff = ref_slam_y
        self.ref_slam_diff = [ref_slam_x - ekf_match_position_x, ref_slam_y - ekf_match_position_y, 0]
        odom_ref_slam_msg = odometry_msg(ref_slam_x, ref_slam_y, position_z, theta_x, theta_y, theta_z + self.angle_offset, t_stamp, 'odom')
        #self.odom_ref_slam_publisher.publish(odom_ref_slam_msg)
        '''
        if match_percentage > self.match_per_threshold: # high priority matching 0.35? 0.4?
            delta_x = position_x - self.last_ekf_match_x
            delta_y = position_y - self.last_ekf_match_y
            estimate_x = self.last_match_x + delta_x
            estimate_y = self.last_match_y + delta_y
            match_odom_error = np.sqrt((ref_slam_x - estimate_x)**2 + (ref_slam_y - estimate_y)**2)
            self.get_logger().info(f"match/odom error = {match_odom_error:.3f} m")
            if match_odom_error < self.odom_error_threshold: # high priority matching 0.35? 0.4?
                self.GpsXY = np.array([ref_slam_x, ref_slam_y ])
                self.get_logger().info(f"!!!!!high priority matching: {match_percentage}!!!!!")
                self.last_match_x = ref_slam_x
                self.last_match_y = ref_slam_y
                self.last_ekf_match_x = position_x
                self.last_ekf_match_y= position_y
                self.odom_ref_slam_publisher.publish(odom_ref_slam_msg)
            else:
                self.GpsXY = np.array([estimate_x, estimate_y])
                self.get_logger().info(f"MISMATCH: score={match_percentage:.3f}, "f"error={match_odom_error:.3f} m")
        else:
            delta_x = position_x - self.last_ekf_match_x
            delta_y = position_y - self.last_ekf_match_y
            estimate_x = self.last_match_x + delta_x
            estimate_y = self.last_match_y + delta_y
            self.GpsXY = np.array([estimate_x, estimate_y])
        '''
        if match_percentage > self.match_per_threshold:
            #self.GpsXY = np.array([ref_slam_x, ref_slam_y])
            self.get_logger().info(f"!!!!!high priority matching: {match_percentage}!!!!!")
            self.match_flag = 1
            self.last_match_x = ref_slam_x
            self.last_match_y = ref_slam_y
            self.last_ekf_match_x = position_x
            self.last_ekf_match_y = position_y
            # 信頼できるマッチング位置を新しい基準にする
            self.ref_slam_track_x = ref_slam_x
            self.ref_slam_track_y = ref_slam_y
            # マッチング開始時のオドメトリ位置を基準にする。
            # シングルスレッドでは、マッチング中に
            # get_odom() が実行されないため、この位置から
            # 処理終了後の移動量を取得できる。
            self.ref_slam_odom_x = position_x
            self.ref_slam_odom_y = position_y
            self.ref_slam_track_initialized = True
            # マッチング直後の位置も従来どおり配信
            #self.odom_ref_slam_publisher.publish(odom_ref_slam_msg)

        else:
            self.match_flag = 0
            delta_x = position_x - self.last_ekf_match_x
            delta_y = position_y - self.last_ekf_match_y
            estimate_x = self.last_match_x + delta_x
            estimate_y = self.last_match_y + delta_y
            self.GpsXY = np.array([estimate_x, estimate_y])
            self.ref_slam_track_initialized = False
        '''
        if match_percentage > self.match_per_threshold: # high priority matching 0.35? 0.4?
            self.GpsXY = np.array([ref_slam_x, ref_slam_y ])
            self.get_logger().info(f"!!!!!high priority matching: {match_percentage}!!!!!")
            self.last_match_x = ref_slam_x
            self.last_match_y = ref_slam_y
            self.last_ekf_match_x = position_x
            self.last_ekf_match_y= position_y
            self.odom_ref_slam_publisher.publish(odom_ref_slam_msg)
        else:
            delta_x = position_x - self.last_ekf_match_x
            delta_y = position_y - self.last_ekf_match_y
            estimate_x = self.last_match_x + delta_x
            estimate_y = self.last_match_y + delta_y
            self.GpsXY = np.array([estimate_x, estimate_y])
            #self.GpsXY = np.array([position_x, position_y ])
        '''
        #self.robot_yaw = (theta_z + self.angle_offset) / 180 * math.pi
        self.robot_yaw = (ekf_theta_z + self.angle_offset) / 180 * math.pi
        #self.robot_yaw = (ekf_theta_z) / 180 * math.pi
        #print(f"GpsXY = {self.GpsXY}")
        waypoint_path = path_msg(self.waypoints, t_stamp, 'odom')
        self.waypoint_path_publisher.publish(waypoint_path) 
        match_msg = std_msgs.Int32()
        match_msg.data = self.match_flag
        self.match_success_pub.publish(match_msg)

        ########## map obs set ############
        resolution = self.global_reflect_map_resolution[self.current_waypoint]
        map_obs = self.reflect_map_obs_matrices[self.current_waypoint]
        #rotate image
        map_obs = cv2.normalize(map_obs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        #map_obs = self.rotate_image(map_obs, -self.angle_offset)
        map_obs_index = np.where(map_obs>0)
        if len(map_obs_index[0]) >0:
            if map_obs_set == 1:
                ### ekf pos ###
                map_obs_x =  map_obs_index[1] * resolution - MAP_RANGE_GL + position_map[0] - self.ref_slam_diff[0]
                map_obs_y = -map_obs_index[0] * resolution + MAP_RANGE_GL + position_map[1] - self.ref_slam_diff[1]
            else:
                ### global map pos ###
                map_obs_x =  map_obs_index[1] * resolution - MAP_RANGE_GL + position_map[0] #- self.ref_slam_diff[0]
                map_obs_y = -map_obs_index[0] * resolution + MAP_RANGE_GL + position_map[1] #- self.ref_slam_diff[1]
            map_obs_z = np.zeros([1,len(map_obs_x)]) 
            map_obs_intensity = np.zeros([1,len(map_obs_x)]) 
            map_obs_matrix = np.vstack((map_obs_x, map_obs_y, map_obs_z, map_obs_intensity))
            map_obs_msg = point_cloud_intensity_msg(map_obs_matrix.T, t_stamp, 'odom')
            self.map_obs_publisher.publish(map_obs_msg) 

    def extract_layer_maps(self, reflect_map_obs):
        # OpenCVはBGR順
        ground = reflect_map_obs[:, :, 0]
        mid    = reflect_map_obs[:, :, 1]
        high   = reflect_map_obs[:, :, 2]
        return ground, mid, high

    def preprocess_layer(self, img):
        #img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        #img = img.astype(np.uint8)
        # ノイズ除去
        img = img.astype(np.uint8)

        kernel = np.ones((3,3), np.uint8)
        img = cv2.dilate(img, kernel, iterations=1)

        img = cv2.GaussianBlur(img, (5,5), 0)
        return img

    # サーバーにアクションを送信する関数
    def send_action_request(self, target_yaw=-90):
        goal_msg = StopFlag.Goal()

        # stop変数の状態でaの値を決定
        if self.stop: # True
            goal_msg.a = 1  # stop
            goal_msg.b = target_yaw
        else: # False
            goal_msg.a = 0  # go
            goal_msg.b = 0

        # アクションサーバーが利用可能になるまで待機
        self.action_client.wait_for_server()

        # アクションを非同期で送信
        self.future = self.action_client.send_goal_async(goal_msg, feedback_callback=self.feedback_callback)
        self.future.add_done_callback(self.response_callback)

    # フィードバックを受け取るコールバック関数
    def feedback_callback(self, feedback):
        self.get_logger().info(f"Received feedback: {feedback.feedback.rate}")

    # 結果を受け取るコールバック関数
    def response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info("Goal rejected")
            return

        self.get_logger().info("Goal accepted")

        self.result_future = goal_handle.get_result_async()
        self.result_future.add_done_callback(self.result_callback)

    # 結果のコールバック
    def result_callback(self, future):
        result = future.result().result
        self.get_logger().info(f"Result: {result.sum}")
        
    def waypoint_manager(self):
        self.time_stamp = self.get_clock().now().to_msg()
        #self.get_logger().info('waypoint manager cntl')
        ###### odom position ######
        #position_x=self.ekf_position_x; position_y=self.ekf_position_y; 
        theta_x=self.theta_x; theta_y=self.theta_y; theta_z=self.theta_z #-self.angle_offset;
        ###### ekf position ######
        position_x=self.ekf_position_x; position_y=self.ekf_position_y; 
        #position_x=self.fused_msg.pose.pose.position.x; position_y=self.fused_msg.pose.pose.position.y; 
        #theta_x=self.ekf_theta_x; theta_y=self.ekf_theta_y; theta_z=self.ekf_theta_z-self.angle_offset;
        flio_q_x = self.fused_msg.pose.pose.orientation.x
        flio_q_y = self.fused_msg.pose.pose.orientation.y
        flio_q_z = self.fused_msg.pose.pose.orientation.z
        flio_q_w = self.fused_msg.pose.pose.orientation.w
        roll, pitch, yaw = quaternion_to_euler(flio_q_x, flio_q_y, flio_q_z, flio_q_w)
        ekf_theta_z = yaw /math.pi*180
        #ekf_theta_z=self.ekf_theta_z;
        ###### map ekf position ###
        #position_x= self.fused_msg.pose.pose.position.x
        #position_y= self.fused_msg.pose.pose.position.y
        #theta_z = self.robot_yaw
        
        #waypoint theta & dist
        #set_waypoint = [self.waypoints[0,self.current_waypoint] - (position_x - odom_position_x), self.waypoints[1,self.current_waypoint] - (position_y - odom_position_y), self.waypoints[2,self.current_waypoint]]
        #set_waypoint = self.waypoints[:,self.current_waypoint] - self.ref_slam_diff
        set_waypoint = self.waypoints[:,self.current_waypoint]
        
        relative_point_x = set_waypoint[0] - position_x
        relative_point_y = set_waypoint[1] - position_y
        relative_point = np.vstack((relative_point_x, relative_point_y, self.waypoints[2,self.current_waypoint]))
        relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -theta_z)
        waypoint_rad = math.atan2(relative_point_rot[1], relative_point_rot[0])
        waypoint_dist = math.sqrt(relative_point_x**2 + relative_point_y**2)
        waypoint_theta = abs(waypoint_rad * (180 / math.pi))
        #self.get_logger().info('####### waypoint_theta : %f #######' % (waypoint_theta))
        
        #set judge dist
        waypoint_range = self.waypoint_range
        waypoint_range_list = self.waypoint_range_list[self.waypoint_range_list[:, 0] == self.current_waypoint]

        if len(waypoint_range_list) > 0:
            waypoint_range = waypoint_range_list[0, 1]
        #if 36 <= self.current_waypoint <= 37:
        #    waypoint_range = 1.5
        #else:
        #    waypoint_range = self.waypoint_range
        #if abs(waypoint_theta) > 90:
        #    waypoint_range = self.waypoint_range
        #else:
        #    waypoint_range = self.waypoint_range
        #check if the waypoint reached
        if waypoint_dist < waypoint_range:
            #self.current_waypoint += 1
            if self.current_waypoint < len(self.waypoints[0,:])-1:
                self.current_waypoint += 1
            else:
                # goal:stopをtrueにしてアクションを再送信
                self.stop = True
                self.get_logger().info("Stop flag reset to True")
                self.send_action_request()
        
            #if self.current_waypoint > (len(self.waypoints[0,:]) - 1):
            #    self.stop_flag = 1
            #    self.get_logger().info('GOAL : stop_flag = %f' % (self.stop_flag))
        #self.get_logger().info('current_waypoint:x = %f, y = %f : waypoint_no = %f' % (self.waypoints[0,self.current_waypoint], self.waypoints[1,self.current_waypoint], self.current_waypoint))
        
        #buff
        self.set_waypoint = set_waypoint
        
        #publish
        pose_array = self.current_waypoint_msg(set_waypoint, 'odom')
        self.current_waypoint_publisher.publish(pose_array)
        self.waypoint_number_pub.publish(std_msgs.Int32(data=self.current_waypoint))

        try:
            self.publish_waypoint_markers()
        except Exception as e:
            self.get_logger().warn(f"publish_waypoint_markers error: {e}")
    
    def publish_waypoint_markers(self):
        if self.waypoints is None:
            return
        
        npts = self.waypoints.shape[1]  # waypointの総数
        now = self.get_clock().now().to_msg()

        # ① SPHERE_LIST：全waypointを球で表示
        # SPHERE_LISTは「1つのMarkerメッセージで複数の球をまとめて送れる」型
        sphere = Marker()
        sphere.header.frame_id = 'odom'
        sphere.header.stamp = now
        sphere.ns = 'waypoints'
        sphere.id = 0
        sphere.type = Marker.SPHERE_LIST
        sphere.action = Marker.ADD
        sphere.scale.x = 0.4          # 球の直径[m]
        sphere.scale.y = 0.4
        sphere.scale.z = 0.4
        sphere.color.r = 0.0
        sphere.color.g = 1.0          # 緑色
        sphere.color.b = 0.0
        sphere.color.a = 0.9          # 透明度
        # lifetime=0で明示的に消すまで永続表示
        sphere.lifetime = rclpy.duration.Duration(seconds=0).to_msg()

        for i in range(npts):
            p = geometry_msgs.Point()
            p.x = float(self.waypoints[0, i])
            p.y = float(self.waypoints[1, i])
            p.z = 0.0
            sphere.points.append(p)
        
        self.marker_pub.publish(sphere)

        # ② TEXT_VIEW_FACING：各waypointの上に番号を表示
        # MarkerArrayは「複数のMarkerをまとめて1トピックで送る」型
        label_array = MarkerArray()

        for i in range(npts):
            label = Marker()
            label.header.frame_id = 'odom'
            label.header.stamp = now
            label.ns = 'waypoint_labels'
            label.id = i                          # 各テキストに固有ID
            label.type = Marker.TEXT_VIEW_FACING  # 常にカメラ方向を向くテキスト
            label.action = Marker.ADD
            label.pose.position.x = float(self.waypoints[0, i])
            label.pose.position.y = float(self.waypoints[1, i])
            label.pose.position.z = 0.8           # 球の少し上に表示
            label.scale.z = 0.5                   # テキストの高さ[m]
            label.color.r = 1.0
            label.color.g = 1.0
            label.color.b = 1.0                   # 白色
            label.color.a = 1.0
            label.lifetime = rclpy.duration.Duration(seconds=0).to_msg()
            label.text = str(i)                   # waypoint番号を文字列で
            label_array.markers.append(label)

        self.label_marker_pub.publish(label_array)
        
    def get_odom(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        self.position_x = x
        self.position_y = y
        self.position_z = msg.pose.pose.position.z
        #self.get_logger().info(f"[get_odom] x={self.position_x:.3f}, "f"y={self.position_y:.3f}")
        # ==================================================
        # odom jump detection
        # ==================================================
        odom_jump = False
        current_raw_pos = np.array([x, y])

        if self.last_odom_raw_pos is not None:
            odom_delta = current_raw_pos - self.last_odom_raw_pos
            odom_distance = np.linalg.norm(odom_delta)
            if odom_distance > self.max_odom_jump:
                odom_jump = True
                self.get_logger().warning(f"ODOM JUMP DETECTED: " f"distance={odom_distance:.3f} m")

        # 飛んだ後の位置も新しい基準位置として保存
        self.last_odom_raw_pos = current_raw_pos
        
        flio_q_x = msg.pose.pose.orientation.x
        flio_q_y = msg.pose.pose.orientation.y
        flio_q_z = msg.pose.pose.orientation.z
        flio_q_w = msg.pose.pose.orientation.w
        roll, pitch, yaw = quaternion_to_euler(flio_q_x, flio_q_y, flio_q_z, flio_q_w)
        
        self.theta_x = 0 #roll /math.pi*180
        self.theta_y = 0 #pitch /math.pi*180
        self.theta_z = yaw /math.pi*180
        if self.ref_slam_track_initialized:
            if odom_jump:
                # 急激な位置ジャンプによる移動量は無視
                self.get_logger().warning("ODOM JUMP: skip ref_slam tracking delta")
            else:
                dx = x - self.ref_slam_odom_x
                dy = y - self.ref_slam_odom_y
                self.ref_slam_track_x += dx
                self.ref_slam_track_y += dy

            # 次回の差分計算の基準を更新
            self.ref_slam_odom_x = x
            self.ref_slam_odom_y = y

            # 他の処理でも最新の推定位置を参照できるようにする
            self.ref_slam_x_buff = self.ref_slam_track_x
            self.ref_slam_y_buff = self.ref_slam_track_y

            # 最新の推定位置を /odom_ref_slam として配信
            odom_ref_slam_msg = odometry_msg(self.ref_slam_track_x, self.ref_slam_track_y, self.position_z, self.theta_x, self.theta_y, self.theta_z + self.angle_offset, msg.header.stamp, 'odom')
            self.GpsXY = np.array([self.ref_slam_track_x, self.ref_slam_track_y])
            self.odom_ref_slam_publisher.publish(odom_ref_slam_msg)
        
        ########### ekf ###########
        # current_time = self.get_clock().now().to_msg()
        diff_time_stamp = Clock(clock_type=ClockType.ROS_TIME).now()
        current_time = diff_time_stamp.nanoseconds / 1000000000
        if self.prev_time is not None:
            self.SmpTime = current_time - self.prev_time
        else:
            self.SmpTime = 0.1
        self.prev_time = current_time
                
        current_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y
        ])
        if self.prev_pos is not None:
            if odom_jump:
                # ジャンプによる速度の異常値を防ぐ
                self.Speed = 0.0
            else:
                distance = np.linalg.norm(current_pos - self.prev_pos)
                self.Speed = distance / self.SmpTime
        else:
            self.Speed = 0
        self.prev_pos = current_pos
        self.is_initialized = True # 初期化フラグを立てる

        if self.current_waypoint >= 437: # after siyakusyo oudanhodou2
            if self.stop_num <= 14:
                self.stop_num = 15
        elif self.current_waypoint >= 420: # after dourotan6
            if self.stop_num <= 13:
                self.stop_num = 14
        elif self.current_waypoint >= 414: # after dourotan5
            if self.stop_num <= 12:
                self.stop_num = 13
        elif self.current_waypoint >= 380: # after dourotan4
            if self.stop_num <= 11:
                self.stop_num = 12
        elif self.current_waypoint >= 362: # after singou2
            if self.stop_num <= 10:
                self.stop_num = 11
        elif self.current_waypoint >= 307: # after 90do dourotan2
            if self.stop_num <= 8:
                self.stop_num = 9
        elif self.current_waypoint >= 202: # after 90do dourotan2
            if self.stop_num <= 7:
                self.stop_num = 8
        elif self.current_waypoint >= 154: # after singou1
            if self.stop_num <= 6:
                self.stop_num = 7
        elif self.current_waypoint >= 130: # after dourotan3
            if self.stop_num <= 4:
                self.stop_num = 5
        elif self.current_waypoint >= 100: # after dourotan2 
            if self.stop_num <= 3:
                self.stop_num = 4
        elif self.current_waypoint >= 93: # after dourotan1
            if self.stop_num <= 2:
                self.stop_num = 3
        elif self.current_waypoint >= 79: # after siyakusyo oudanhodou2
            if self.stop_num <= 1:
                self.stop_num = 2
        
    def get_ekf_odom(self, msg):
        self.ekf_position_x = msg.pose.pose.position.x + self.start_position_init_x
        self.ekf_position_y = msg.pose.pose.position.y + self.start_position_init_y
        self.ekf_position_z = msg.pose.pose.position.z
        
        flio_q_x = msg.pose.pose.orientation.x
        flio_q_y = msg.pose.pose.orientation.y
        flio_q_z = msg.pose.pose.orientation.z
        flio_q_w = msg.pose.pose.orientation.w
        roll, pitch, yaw = quaternion_to_euler(flio_q_x, flio_q_y, flio_q_z, flio_q_w)
        
        self.ekf_theta_x = 0 #roll /math.pi*180
        self.ekf_theta_y = 0 #pitch /math.pi*180
        self.ekf_theta_z = yaw /math.pi*180
        self.ekf_orientation_z = flio_q_z
        self.ekf_orientation_w = flio_q_w

    def sad_score(self, img1, img2): 
        return np.sum(np.abs(img1.astype(np.int16) - img2.astype(np.int16)))
    
    def find_best_rotation_angle(self, img1, img2, angle_range, step): 
        best_angle = 0 
        min_sad = float('inf') 
        total_pixels = img1.shape[0] * img1.shape[1]
        angle_set = np.arange(-angle_range, angle_range+step, step)
        #print(f"angle_set: {angle_set}")
        for angle in angle_set: 
            M = cv2.getRotationMatrix2D((img1.shape[1] // 2, img1.shape[0] // 2), angle, 1.0) 
            rotated_img = cv2.warpAffine(img1, M, (img1.shape[1], img1.shape[0])) 
            sad = self.sad_score(rotated_img, img2) 
            match_rate = (total_pixels - sad) / total_pixels * 100 # 絶対差の逆数として計算
            #print(f"angle:match_rate: {angle, match_rate}")
            if sad < min_sad: 
                min_sad = sad 
                best_angle = angle 
        #self.angle_offset = best_angle
        #print(f"self.angle_offset: {self.angle_offset}")
        return best_angle, min_sad   
    
    def rotate_image(self, image, angle): 
        # 画像の中心を計算 
        (h, w) = image.shape[:2] 
        center = (w // 2, h // 2) 
        # 回転行列を生成 
        M = cv2.getRotationMatrix2D(center, angle, 1.0) 
        # 画像を回転 
        rotated_image = cv2.warpAffine(image, M, (w, h)) 
        return rotated_image
    
    def current_waypoint_msg(self, waypoint, set_frame_id):
        pose_array = geometry_msgs.PoseArray()
        pose_array.header.frame_id = set_frame_id
        pose_array.header.stamp = self.time_stamp
        pose = geometry_msgs.Pose()
        pose.position.x = waypoint[0]
        pose.position.y = waypoint[1]
        pose.position.z = waypoint[2]
        
        pose.orientation.x = 0.0
        pose.orientation.y = 0.0
        pose.orientation.z = 0.0
        pose.orientation.w = 1.0
        pose_array.poses.append(pose)
        
        return pose_array
        
    ############ ekf #############
    def yaw_to_orientation(self, yaw):
        orientation_z = np.sin(yaw / 2.0)
        orientation_w = np.cos(yaw / 2.0)
        return orientation_z, orientation_w
        
    def initializeGPS(self, GpsXY, GTheta, SmpTime):
        self.GTheta0 = GTheta
        self.XX = np.array(
            [GpsXY[0], GpsXY[1], np.cos(GTheta), np.sin(GTheta)])
        self.w = np.array([(1.379e-3)**2, (0.03 * np.pi / 180 * SmpTime)**2])
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.Q = np.array(
            [[(1.379e-3)**2, 0], [0, (0.03 * np.pi / 180 * SmpTime)**2]])
        G0 = np.array([[1, 0], [0, 0], [0, 0], [0, 1]])
        self.P = G0 @ self.Q @ G0.T
        
    def KalfGPSXY(self, Speed, SmpTime, GTheta, GpsXY, R1, R2):
        if not self.is_initialized:
            return np.array([0, 0])

        if self.H is None:
            self.initializeGPS(GpsXY, GTheta, SmpTime)

        self.R = np.array([[R1, 0], [0, R2]])

        DTheta = GTheta - self.GTheta0
        self.GTheta0 = GTheta

        # equation of state F G
        F = np.array([
            [1, 0, Speed * SmpTime *
                np.cos(DTheta), -Speed * SmpTime * np.sin(DTheta)],
            [0, 1, Speed * SmpTime *
                np.sin(DTheta), Speed * SmpTime * np.cos(DTheta)],
            [0, 0, np.cos(DTheta), -np.sin(DTheta)],
            [0, 0, np.sin(DTheta), np.cos(DTheta)]
        ])

        G = np.array([
            [np.cos(GTheta), -Speed * SmpTime * np.sin(GTheta)],
            [np.sin(GTheta), Speed * SmpTime * np.cos(GTheta)],
            [0, -np.sin(GTheta)],
            [0, np.cos(GTheta)]
        ])

        Y = np.array([GpsXY[0], GpsXY[1]])

        self.XX = F @ self.XX  # filter equation
        self.P = F @ self.P @ F.T + G @ self.Q @ G.T  # Prior Error Covariance
        # kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(self.H @
                                              self.P @ self.H.T + self.R)
        self.XX = self.XX + K @ (Y - self.H @ self.XX)  # estimated value
        self.P = self.P - K @ self.H @ self.P  # Posterior Error Covariance

        return self.XX[:2]
        
    def publish_fused_value(self):
        #if self.Speed is not None and self.SmpTime is not None and self.GTheta is not None:
        print("publish_fused_value called")
        if self.Speed is not None and self.SmpTime is not None :
            print("test 0")
            if self.GpsXY is not None :
                print("test 1")
                kalf_speed = self.Speed * self.kalf_speed_param
                fused_value = self.KalfGPSXY(kalf_speed, self.SmpTime, self.robot_yaw, self.GpsXY, self.R1, self.R2)    
                
                robot_orientation = self.yaw_to_orientation(self.robot_yaw)
                self.robot_orientationz = robot_orientation[0]
                self.robot_orientationw = robot_orientation[1]

                self.fused_msg.pose.pose.position.x = float(fused_value[0])
                self.fused_msg.pose.pose.position.y = float(fused_value[1])
                self.fused_msg.pose.pose.orientation.z = float(
                    self.robot_orientationz)
                self.fused_msg.pose.pose.orientation.w = float(
                    self.robot_orientationw)
                
                self.fused_msg.header.stamp = self.get_clock().now().to_msg()
                self.fused_msg.header.frame_id = "odom"
                self.fused_pub.publish(self.fused_msg)
                if self.ekf_publish_TF:
                    t = TransformStamped()
                    t.header.stamp = self.get_clock().now().to_msg()
                    t.header.frame_id = "odom"
                    t.child_frame_id = "base_footprint"
                    t.transform.translation.x = float(fused_value[0])
                    t.transform.translation.y = float(fused_value[1])
                    t.transform.translation.z = 0.0
                    t.transform.rotation.x = 0.0
                    t.transform.rotation.y = 0.0
                    t.transform.rotation.z = float(self.robot_orientationz)
                    t.transform.rotation.w = float(self.robot_orientationw)
                    self.br.sendTransform(t)
                    print("send tf 1")
                #print(f"fused_value: {fused_value}")
            else:
                print("test 3")
                ekf_position_x = self.ekf_position_x
                ekf_position_y = self.ekf_position_y
                ekf_position_z = self.ekf_position_z
                flio_q_z = self.ekf_orientation_z
                flio_q_w = self.ekf_orientation_w
                if self.ekf_publish_TF:
                    t = TransformStamped()
                    t.header.stamp = self.get_clock().now().to_msg()
                    t.header.frame_id = "odom"
                    t.child_frame_id = "base_footprint"
                    t.transform.translation.x = ekf_position_x
                    t.transform.translation.y = ekf_position_y
                    t.transform.translation.z = 0.0
                    t.transform.rotation.x = 0.0
                    t.transform.rotation.y = 0.0
                    t.transform.rotation.z = flio_q_z
                    t.transform.rotation.w = flio_q_w
                    self.br.sendTransform(t)
                    print("send tf 3")
        else:
            print("test 2")
            ekf_position_x = self.ekf_position_x
            ekf_position_y = self.ekf_position_y
            ekf_position_z = self.ekf_position_z
            flio_q_z = self.ekf_orientation_z
            flio_q_w = self.ekf_orientation_w
            if self.ekf_publish_TF:
                t = TransformStamped()
                t.header.stamp = self.get_clock().now().to_msg()
                t.header.frame_id = "odom"
                t.child_frame_id = "base_footprint"
                t.transform.translation.x = ekf_position_x
                t.transform.translation.y = ekf_position_y
                t.transform.translation.z = 0.0
                t.transform.rotation.x = 0.0
                t.transform.rotation.y = 0.0
                t.transform.rotation.z = flio_q_z
                t.transform.rotation.w = flio_q_w
                self.br.sendTransform(t)
                print("send tf 2")
        
        #print(f"GpsXY = {self.GpsXY}")

    def get_topk_template_matches(self, global_map, local_map, pixel, global_map_range, local_map_range, position_map, top_k=5):
        result = cv2.matchTemplate(global_map.astype(np.uint8), local_map.astype(np.uint8), cv2.TM_CCOEFF_NORMED) # TM_CCOEFF_NORMED / TM_SQDIFF_NORMED
        candidates = []
        result_copy = result.copy()
        for _ in range(top_k):
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result_copy)
            max_loc_x = max_loc[0] / pixel
            max_loc_y = max_loc[1] / pixel
            pos_x = (position_map[0] - global_map_range + max_loc_x + local_map_range)
            pos_y = (position_map[1] + global_map_range - max_loc_y - local_map_range)
            candidates.append({"score": float(max_val), "x": float(pos_x), "y": float(pos_y), "loc": max_loc}) # max_val / 1.0 - min_val

            # 近傍抑制
            cv2.circle(result_copy, max_loc, 30, -1, thickness=-1)

        return candidates
    
    def masked_match_template_global(self, global_img, local_img, global_mask, method):
        """
        global_mask == 1 の画素だけを照合スコアに使用する。
        global_mask == 0 の画素はスコア計算から除外する。
        """

        global_img = global_img.astype(np.float32)
        local_img = local_img.astype(np.float32)
        global_mask = global_mask.astype(np.float32)

        h, w = local_img.shape
        ones = np.ones((h, w), dtype=np.float32)

        # 各候補位置での有効画素数
        n = cv2.matchTemplate(
            global_mask, ones, cv2.TM_CCORR
        )

        # 有効画素に限定した global 側の総和・二乗和
        masked_global = global_img * global_mask

        sum_g = cv2.matchTemplate(
            masked_global, ones, cv2.TM_CCORR
        )
        sum_g2 = cv2.matchTemplate(
            global_img ** 2 * global_mask, ones, cv2.TM_CCORR
        )

        # 有効画素に限定した local 側の総和・二乗和
        sum_t = cv2.matchTemplate(
            global_mask, local_img, cv2.TM_CCORR
        )
        sum_t2 = cv2.matchTemplate(
            global_mask, local_img ** 2, cv2.TM_CCORR
        )

        # 有効画素に限定した積和
        sum_gt = cv2.matchTemplate(
            masked_global, local_img, cv2.TM_CCORR
        )

        eps = 1e-6

        if method == cv2.TM_CCOEFF_NORMED:
            # マスク付き zero-mean normalized cross-correlation
            numerator = sum_gt - sum_g * sum_t / (n + eps)

            var_g = np.maximum(
                sum_g2 - sum_g ** 2 / (n + eps), 0
            )
            var_t = np.maximum(
                sum_t2 - sum_t ** 2 / (n + eps), 0
            )

            denominator = np.sqrt(var_g * var_t)
            result = numerator / (denominator + eps)

        elif method == cv2.TM_CCORR_NORMED:
            # マスク付き normalized cross-correlation
            denominator = np.sqrt(sum_g2 * sum_t2)
            result = sum_gt / (denominator + eps)

        else:
            raise ValueError("Unsupported template matching method")

        # 有効画素が少なすぎる候補は無効化する
        min_valid_pixels = 0.5 * h * w
        result[n < min_valid_pixels] = -1.0

        # NaN / Inf 対策
        result = np.nan_to_num(
            result, nan=-1.0, posinf=-1.0, neginf=-1.0
        )

        return result

    def get_topk_template_matches_multilayer(self, global_ground, global_mid, global_high, local_ground, local_mid, local_high, pixel, global_map_range, local_map_range, position_map,top_k=5):
        # --------------------------
        # layer matching
        # --------------------------
        # 右半分を除外する waypoint
        exclude_right_waypoints = self.right_half_exclude_waypoints

        '''
        if self.current_waypoint in exclude_right_waypoints:
            # global map の右半分を無効化
            global_mask = np.ones(global_ground.shape, dtype=np.float32)
            global_mask[:, global_ground.shape[1] // 2:] = 0.0
            res_ground = self.masked_match_template_global(global_ground, local_ground, global_mask, cv2.TM_CCOEFF_NORMED)
            res_mid = self.masked_match_template_global(global_mid, local_mid, global_mask, cv2.TM_CCORR_NORMED)
            res_high = self.masked_match_template_global(global_high, local_high, global_mask, cv2.TM_CCORR_NORMED)
        else:
            res_ground = cv2.matchTemplate(global_ground, local_ground, cv2.TM_CCOEFF_NORMED)
            res_mid = cv2.matchTemplate(global_mid, local_mid, cv2.TM_CCORR_NORMED)
            res_high = cv2.matchTemplate(global_high, local_high, cv2.TM_CCORR_NORMED)
        '''
        res_ground = cv2.matchTemplate(global_ground, local_ground, cv2.TM_CCOEFF_NORMED)
        res_mid = cv2.matchTemplate(global_mid, local_mid, cv2.TM_CCORR_NORMED)
        res_high = cv2.matchTemplate(global_high, local_high, cv2.TM_CCORR_NORMED)
        #robot_pos = np.array([self.fused_msg.pose.pose.position.x, self.fused_msg.pose.pose.position.y])
        #ground_msg = self.scoremap_to_occgrid(res_ground, 1.0 / pixel, robot_pos, global_map_range, self.get_clock().now().to_msg(), "odom")
        #self.scoremap_ground_publisher.publish(ground_msg)
        #mid_msg = self.scoremap_to_occgrid(res_mid, 1.0 / pixel, robot_pos, global_map_range, self.get_clock().now().to_msg(), "odom")
        #self.scoremap_mid_publisher.publish(mid_msg)
        #high_msg = self.scoremap_to_occgrid(res_high, 1.0 / pixel, robot_pos, global_map_range, self.get_clock().now().to_msg(), "odom")
        #self.scoremap_high_publisher.publish(high_msg)
        
        peak_ground = self.calc_peak_ratio(res_ground)
        peak_mid    = self.calc_peak_ratio(res_mid)
        peak_high   = self.calc_peak_ratio(res_high)
        _, max_ground, _, loc_ground = cv2.minMaxLoc(res_ground)
        _, max_mid,    _, loc_mid    = cv2.minMaxLoc(res_mid)
        _, max_high,   _, loc_high   = cv2.minMaxLoc(res_high)
        psr_ground = self.calc_psr(res_ground, loc_ground)
        psr_mid = self.calc_psr(res_mid, loc_mid)
        psr_high = self.calc_psr(res_high, loc_high)

        # --------------------------
        # occupancy
        # --------------------------
        occ_ground = self.calc_occupancy_ratio(local_ground)
        occ_mid    = self.calc_occupancy_ratio(local_mid)
        occ_high   = self.calc_occupancy_ratio(local_high)

        if occ_mid < 0.03:
            occ_mid = 0
        if occ_high < 0.03:
            occ_high = 0
        if occ_ground > 0.04:
            rel_mid  = occ_mid  / (occ_ground + 1e-6)
            rel_high = occ_high / (occ_ground + 1e-6)
        else:
            rel_mid  = occ_mid
            rel_high = occ_high
        confidence_mid  = min(1.0, rel_mid)
        confidence_high = min(1.0, rel_high)

        score_mid  = psr_mid  * confidence_mid
        score_high = psr_high * confidence_high
        score_ground = psr_ground

        #score_ground = occ_ground * peak_ground
        #score_mid    = occ_mid    * peak_mid
        #score_high   = occ_high   * peak_high
        #score_ground = psr_ground
        #score_mid    = psr_mid
        #score_high   = psr_high

        #weight_sum = occ_ground + occ_mid + occ_high
        weight_sum = score_ground + score_mid + score_high

        if weight_sum < 1e-6:
            weight_sum = 1.0

        w_ground = score_ground / weight_sum
        w_mid    = score_mid / weight_sum
        w_high   = score_high / weight_sum
        #w_ground = occ_ground / weight_sum
        #w_mid    = occ_mid / weight_sum
        #w_high   = occ_high / weight_sum

        self.get_logger().info(f"occ = "f"{occ_ground:.3f}, "f"{occ_mid:.3f}, "f"{occ_high:.3f}")
        self.get_logger().info(f"score peak = "f"{score_ground:.3f}, "f"{score_mid:.3f}, "f"{score_high:.3f}")
        self.get_logger().info(f"weight = "f"{w_ground:.3f}, "f"{w_mid:.3f}, "f"{w_high:.3f}")

        # --------------------------
        # fusion
        # --------------------------
        result = (w_ground * res_ground + w_mid * res_mid + w_high * res_high)
        candidates = []
        result_copy = result.copy()

        for _ in range(top_k):
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result_copy)
            max_loc_x = max_loc[0] / pixel
            max_loc_y = max_loc[1] / pixel
            pos_x = (position_map[0] - global_map_range + max_loc_x + local_map_range)
            pos_y = (position_map[1] + global_map_range - max_loc_y - local_map_range)
            local_pos_x = (-global_map_range + max_loc_x + local_map_range)
            local_pos_y = (global_map_range - max_loc_y - local_map_range)
            candidates.append({"score": float(max_val), "x": float(pos_x), "y": float(pos_y), "local_x": float(local_pos_x), "local_y": float(local_pos_y), "loc": max_loc})
            cv2.circle(result_copy, max_loc, 30, -1, thickness=-1)

        return candidates

    def calc_psr(self, score_map, peak_loc, exclusion_radius=15):
        h, w = score_map.shape
        mask = np.ones_like(score_map, dtype=np.uint8)
        cv2.circle(mask, peak_loc, exclusion_radius, 0, thickness=-1)
        sidelobe = score_map[mask > 0]

        if len(sidelobe) < 10:
            return 0.0

        mean_side = np.mean(sidelobe)
        std_side  = np.std(sidelobe)

        if std_side < 1e-6:
            return 0.0

        peak = score_map[peak_loc[1], peak_loc[0]]
        psr = (peak - mean_side) / std_side

        return psr
    
    def calc_occupancy_ratio(self, img, threshold=20):
        return np.count_nonzero(img > threshold) / img.size
    
    def calc_peak_ratio(self, score_map):
        max_val = np.max(score_map)
        mean_val = np.mean(score_map)
        peak_ratio = max_val / (mean_val + 1e-6)
        peak_score = max_val - mean_val
        return peak_score

    def verify_candidates_multi_layer(self, candidates):
        if self.current_waypoint != self.last_matching_waypoint:
            self.relocalization_mode = True
            self.last_matching_waypoint = self.current_waypoint
        best_candidate = None
        best_score = -999

        for cand in candidates:
            #dist = np.sqrt((cand["x"] - self.ref_slam_x_buff)**2 + (cand["y"] - self.ref_slam_y_buff)**2)
            dist = np.sqrt((cand["x"] - self.ekf_position_x)**2 + (cand["y"] - self.ekf_position_y)**2)

            # 通常時だけ1.5 mの距離制限を適用
            if dist > self.match_dist:
                continue

            if cand["score"] > best_score:
                best_score = cand["score"]
                best_candidate = cand

        return best_candidate
    
    def estimate_affine_ecc(self, local_img, global_img):
        local_gray = local_img.astype(np.float32) / 255.0
        global_gray = global_img.astype(np.float32) / 255.0
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)

        try:
            cc, warp_matrix = cv2.findTransformECC(global_gray, local_gray, warp_matrix, cv2.MOTION_EUCLIDEAN, criteria)
            dx = warp_matrix[0, 2]
            dy = warp_matrix[1, 2]
            angle = np.degrees(np.arctan2(warp_matrix[1,0], warp_matrix[0,0]))
            return angle, dx, dy, cc

        except cv2.error:
            return 0.0, 0.0, 0.0, 0.0
    
    def scoremap_to_occgrid(self, score_map, resolution, position_map, map_range, stamp, frame_id):
        occ = OccupancyGrid()
        occ.header.stamp = stamp
        occ.header.frame_id = frame_id
        occ.info.resolution = resolution
        occ.info.width = score_map.shape[1]
        occ.info.height = score_map.shape[0]
        occ.info.origin.position.x = float(position_map[0] - map_range)
        occ.info.origin.position.y = float(position_map[1] - map_range)
        occ.info.origin.position.z = 0.0
        occ.info.origin.orientation.w = 1.0
        score = score_map.copy()

        # matchTemplateの値は概ね[-1,1]
        score = (score + 1.0) / 2.0
        score = np.clip(score, 0.0, 1.0)
        score = (score * 100).astype(np.int8)
        score = np.flipud(score)
        occ.data = score.flatten().tolist()
        return occ
    
    def publish_stop_position(self, x, y):
        # ==========================================
        # PointStamped
        # ==========================================
        point_msg = PointStamped()

        point_msg.header.stamp = self.get_clock().now().to_msg()
        point_msg.header.frame_id = "map"

        point_msg.point.x = x
        point_msg.point.y = y
        point_msg.point.z = 0.0

        self.stop_global_pub.publish(point_msg)

        # ==========================================
        # Marker
        # ==========================================
        marker = Marker()
        marker.header.stamp = point_msg.header.stamp
        marker.header.frame_id = "odom"
        marker.ns = "stop_position"
        marker.id = self.stop_num
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.2
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.5
        marker.scale.y = 0.5
        marker.scale.z = 0.5
        marker.color.a = 0.9
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.lifetime.sec = 0

        self.stop_marker_pub.publish(marker)

def crop_center(image, crop_width, crop_height): 
    # 画像の高さと幅を取得 
    height, width = image.shape[:2]
    # 中央の座標を計算 
    center_x, center_y = width // 2, height // 2 
    # 切り抜きの左上と右下の座標を計算 
    x1 = center_x - (crop_width // 2) 
    y1 = center_y - (crop_height // 2) 
    x2 = center_x + (crop_width // 2) 
    y2 = center_y + (crop_height // 2) 
    # 画像を切り抜く 
    cropped_image = image[y1:y2, x1:x2] 
    return cropped_image

def path_msg(waypoints, stamp, parent_frame):
    wp_msg = nav_msgs.Path()
    wp_msg.header.frame_id = parent_frame
    wp_msg.header.stamp = stamp
        
    # ウェイポイントを追加
    for i in range(waypoints.shape[1]):
        waypoint = geometry_msgs.PoseStamped()
        waypoint.header.frame_id = parent_frame
        waypoint.header.stamp = stamp
        waypoint.pose.position.x = waypoints[0, i]
        waypoint.pose.position.y = waypoints[1, i]
        waypoint.pose.position.z = 0.0
        waypoint.pose.orientation.w = 1.0
        wp_msg.poses.append(waypoint)
    return wp_msg

def odometry_msg(pos_x, pos_y, pos_z, theta_x, theta_y, theta_z, stamp, frame_id):
    odom_msg = nav_msgs.Odometry()
    odom_msg.header.stamp = stamp
    odom_msg.header.frame_id = frame_id
    
    # 位置情報を設定
    odom_msg.pose.pose.position.x = pos_x 
    odom_msg.pose.pose.position.y = pos_y
    odom_msg.pose.pose.position.z = pos_z
    
    # YawをQuaternionに変換
    roll = theta_x /180*math.pi
    pitch = theta_y /180*math.pi
    yaw = theta_z /180*math.pi
    quat = transforms3d.euler.euler2quat(roll, pitch, yaw)
    odom_msg.pose.pose.orientation = Quaternion(x=quat[1], y=quat[2], z=quat[3], w=quat[0])
    
    return odom_msg

def rotation_xyz(pointcloud, theta_x, theta_y, theta_z):
    theta_x = math.radians(theta_x)
    theta_y = math.radians(theta_y)
    theta_z = math.radians(theta_z)
    rot_x = np.array([[ 1,                 0,                  0],
                      [ 0, math.cos(theta_x), -math.sin(theta_x)],
                      [ 0, math.sin(theta_x),  math.cos(theta_x)]])
    
    rot_y = np.array([[ math.cos(theta_y), 0,  math.sin(theta_y)],
                      [                 0, 1,                  0],
                      [-math.sin(theta_y), 0, math.cos(theta_y)]])
    
    rot_z = np.array([[ math.cos(theta_z), -math.sin(theta_z), 0],
                      [ math.sin(theta_z),  math.cos(theta_z), 0],
                      [                 0,                  0, 1]])
    rot_matrix = rot_z.dot(rot_y.dot(rot_x))
    #print(f"rot_matrix ={rot_matrix}")
    #print(f"pointcloud ={pointcloud.shape}")
    rot_pointcloud = rot_matrix.dot(pointcloud)
    return rot_pointcloud, rot_matrix
    
def quaternion_to_euler(x, y, z, w):
    # クォータニオンから回転行列を計算
    rot_matrix = np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x**2 + z**2), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x**2 + y**2)]
    ])

    # 回転行列からオイラー角を抽出
    roll = np.arctan2(rot_matrix[2, 1], rot_matrix[2, 2])
    pitch = np.arctan2(-rot_matrix[2, 0], np.sqrt(rot_matrix[2, 1]**2 + rot_matrix[2, 2]**2))
    yaw = np.arctan2(rot_matrix[1, 0], rot_matrix[0, 0])
    return roll, pitch, yaw

def point_cloud_intensity_msg(points, t_stamp, parent_frame):
    # In a PointCloud2 message, the point cloud is stored as an byte 
    # array. In order to unpack it, we also include some parameters 
    # which desribes the size of each individual point.
    ros_dtype = sensor_msgs.PointField.FLOAT32
    dtype = np.float32
    itemsize = np.dtype(dtype).itemsize # A 32-bit float takes 4 bytes.
    data = points.astype(dtype).tobytes() 

    # The fields specify what the bytes represents. The first 4 bytes 
    # represents the x-coordinate, the next 4 the y-coordinate, etc.
    fields = [
            sensor_msgs.PointField(name='x', offset=0, datatype=ros_dtype, count=1),
            sensor_msgs.PointField(name='y', offset=4, datatype=ros_dtype, count=1),
            sensor_msgs.PointField(name='z', offset=8, datatype=ros_dtype, count=1),
            sensor_msgs.PointField(name='intensity', offset=12, datatype=ros_dtype, count=1),
        ]

    # The PointCloud2 message also has a header which specifies which 
    # coordinate frame it is represented in. 
    header = std_msgs.Header(frame_id=parent_frame, stamp=t_stamp)
    

    return sensor_msgs.PointCloud2(
        header=header,
        height=1, 
        width=points.shape[0],
        is_dense=True,
        is_bigendian=False,
        fields=fields,
        point_step=(itemsize * 4), # Every point consists of three float32s.
        row_step=(itemsize * 4 * points.shape[0]), 
        data=data
    )


def make_map_msg(map_data_set, resolution, position, orientation, header_stamp, map_range, frame_id):
    map_data = OccupancyGrid()
    map_data.header.stamp =  header_stamp
    map_data.info.map_load_time = header_stamp
    map_data.header.frame_id = frame_id
    map_data.info.width = map_data_set.shape[0]
    map_data.info.height = map_data_set.shape[1]
    map_data.info.resolution = 1/resolution #50/1000#resolution
    pos_round = np.round(position * resolution) / resolution
    map_data.info.origin.position.x = float(pos_round[0] -map_range) #位置オフセット
    map_data.info.origin.position.y = float(pos_round[1] -map_range)
    map_data.info.origin.position.z = float(0.0) #position[2]
    map_data.info.origin.orientation.w = float(orientation[0])#
    map_data.info.origin.orientation.x = float(orientation[1])
    map_data.info.origin.orientation.y = float(orientation[2])
    map_data.info.origin.orientation.z = float(orientation[3])
    map_data_cv = cv2.flip(map_data_set, 0, dst = None)
    map_data_int8array = [i for row in  map_data_cv.tolist() for i in row]
    map_data.data = Int8MultiArray(data=map_data_int8array).data
    return map_data
        
# mainという名前の関数です。C++のmain関数とは異なり、これは処理の開始地点ではありません。
def main(args=None):
    # rclpyの初期化処理です。ノードを立ち上げる前に実装する必要があります。
    rclpy.init(args=args)
    # クラスのインスタンスを作成
    waypoint_manager_maprun = WaypointManagerMaprun()
    waypoint_manager_maprun.reset_tf_buffer()
    # spin処理を実行、spinをしていないとROS 2のノードはデータを入出力することが出来ません。
    rclpy.spin(waypoint_manager_maprun)
    # 明示的にノードの終了処理を行います。
    waypoint_manager_maprun.destroy_node()
    # rclpyの終了処理、これがないと適切にノードが破棄されないため様々な不具合が起こります。
    rclpy.shutdown()

# 本スクリプト(publish.py)の処理の開始地点です。
if __name__ == '__main__':
    # 関数`main`を実行する。
    main()