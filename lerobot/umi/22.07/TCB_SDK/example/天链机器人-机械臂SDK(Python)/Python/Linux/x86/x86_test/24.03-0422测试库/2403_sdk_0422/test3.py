import nrc_interface as nrc
import time
from _nrc_host import *
import sys
import threading


def robot_state_callback_func(message):
    print(f"[robot_state_callback] 控制器返回: {message}")
    robot_state_callback_func.messages.append(message)
    robot_state_callback_func.event.set()

robot_state_callback_func.messages = []
robot_state_callback_func.event = threading.Event()


class ArmTest:
    #modbus
    def demo_finger_modbus_rtu(self, socketFd):
        """
        Modbus RTU 控制灵巧手 Demo（Python版）
        :param socketFd: 套接字文件描述符

        串口号是2
        """
        master_id = 1  # 主站ID（0~8均可）

        # =================================================
        # 1 配置 Modbus RTU 参数
        # =================================================
        param = nrc.ModbusMasterParameter()
      
        param.type = "RTU"
        param.startAddress = True  # False=地址从1开始

        # RTU 串口参数
        param.RTU.slaveId = 2        # 从站ID
        param.RTU.port = 2           # 串口号
        param.RTU.baudrate = 115200  # 波特率
        param.RTU.checkBit = "N"  # 校验位
        param.RTU.dataBit = 8        # 数据位
        param.RTU.stopBit = 1        # 停止位

        # =================================================
        # 2 写入主站参数
        # =================================================
        ret = nrc.modbus_set_master_parameter(socketFd, master_id, param)
        if ret != nrc.SUCCESS:
            print("设置Modbus RTU参数失败")
            return
        print("设置Modbus RTU参数成功")

        # =================================================
        # 3 打开 Modbus 主站
        # =================================================
        ret = nrc.modbus_open_master(socketFd, master_id)
        if ret != nrc.SUCCESS:
            print("打开Modbus主站失败")
            return
        print("打开Modbus主站成功")

        time.sleep(1)


      

        # =================================================
        # 4 写多个寄存器（控制灵巧手）
        # =================================================
        control_data = [20000,0,20000,0,0]

        ret = nrc.modbus_write_multiple_holding_registers(
            socketFd,
            master_id,
            1135,        # 起始地址
            control_data # 数据
        )
        if ret != nrc.SUCCESS:
            print("写多个寄存器失败")
            return
        print("写多个寄存器成功")

        time.sleep(1)

        # =================================================
        # 5 读取寄存器验证
        # =================================================
        read_back = nrc.VectorInt()

        ret = nrc.modbus_read_holding_registers(
            socketFd,
            master_id,
            1155,  # 起始地址
            5,     # 读取数量
            read_back
        )
        if ret != nrc.SUCCESS:
            print("读取寄存器失败")
            return

        print("\n[结果] 读取数据：", end="")
        for v in read_back:
            print(v, end=" ")
        print()

        print("\n[完成] 灵巧手 Modbus RTU Demo 执行完毕！")
    #关节运动movej
    def demo_arm_movej(self, socket_fd):
        """
        七轴机械臂 MoveJ 运动 Demo
        """
        print("开始伺服上电...")
        nrc.set_servo_state(socket_fd, 1)    
        nrc.set_servo_poweron(socket_fd)   
        print("伺服已上电")
        time.sleep(1)

        moveCmd = nrc.MoveCmd()
        target = [50, 0, 0, 0, 0, 0, 0]
        moveCmd.targetPosValue.resize(7)  

        for i in range(7):
            moveCmd.targetPosValue[i] = target[i]    

        moveCmd.coord = 0
        moveCmd.velocity = 20
        moveCmd.acc = 100
        moveCmd.dec = 100
        moveCmd.pl = 5 

        ret = nrc.robot_movej(socket_fd, moveCmd)
        print(f"调用返回值(ret) = {ret}")
        time.sleep(10)
        print("指令发送完成")
    #查询关节信息 
    def demo_get_joint_info(self, socketFd, joint_id):
        joint_param = nrc.RobotJointParam()
        ret = nrc.get_robot_joint_param(socketFd, joint_id, joint_param)
        
        if ret != nrc.SUCCESS:
            print(f"查询轴{joint_id}失败")
            return
        
        print(f"=== 轴{joint_id} ===")
        print(f"减速比          : {joint_param.reducRatio}")
        print(f"编码器分辨率     : {joint_param.encoderResolution}")
        print(f"软正限位        : {joint_param.posSWLimit}")
        print(f"软负限位        : {joint_param.negSWLimit}")
        print(f"额定转速        : {joint_param.ratedRotSpeed}")
        print(f"最大转速        : {joint_param.maxRotSpeed}")
        print(f"额定速度        : {joint_param.ratedVel}")
        print(f"最大加速度      : {joint_param.maxAcc}")
        print(f"最大减速度      : {joint_param.maxDecel}")
        print(f"电机方向        : {joint_param.direction}")
    
    #关节跟踪模式#servoJ
    def demo_servoJ(self, socket_fd):
 
        
        nrc.set_servo_state(socket_fd, 1)           #就绪状态
        time.sleep(1)
        nrc.set_current_mode(socket_fd, 2)          #运行模式
        nrc.set_speed(socket_fd,30)                 #30%速度
        nrc.set_servo_poweron(socket_fd)            #上电
        vmax = [60, 60, .60, 60, 60, 60, 60]
        amax = [3000, 3000, 3000, 3000, 3000, 3000, 3000]
        jmax = [50000, 50000, 50000, 50000, 50000, 50000, 50000]
        nrc.open_servoJ(socket_fd, vmax, amax, jmax)
        print("打开关节跟踪模式")
        print(f"> 速度约束: {vmax} °/s")
        print(f"> 加速度约束: {amax} °/s²")
        print(f"> 加加速度约束: {jmax} °/s³")
        print("=== 高频小增量关节跟踪启动 ===")
        time.sleep(0.2)
        
        q = [0, 0, 0, 0, 0, 0, 0]  #目标位置，关节一从0到100度
        while q[0] < 60:
            q[0] += 1
            nrc.set_servoJ_pos(socket_fd, q)
            time.sleep(0.01) #发送频率，10ms/次，可以改
        
        time.sleep(5)        #确保停下来
        nrc.close_servoJ(socket_fd)
        print("=== 跟踪结束 ===")

   # 直线运动 movel  
    def demo_arm_movel(self, socket_fd):
        print("开始伺服上电...")
        nrc.set_servo_state(socket_fd, 1)    
        nrc.set_servo_poweron(socket_fd)   
        print("伺服已上电")
        time.sleep(1)
        moveCmd = nrc.MoveCmd() 
        target = [140, 199, 243, 3.14, 0, 0, -1]#目标位置，直角坐标系
        moveCmd.targetPosValue.resize(7)  
        for i in range(7):
            moveCmd.targetPosValue[i] = target[i]  

        moveCmd.coord = 1
        moveCmd.velocity = 100
        moveCmd.acc = 100
        moveCmd.dec = 100
        
        ret = nrc.robot_movel(socket_fd, moveCmd)
        print(f"直线运动调用返回值(ret) = {ret}")
        time.sleep(10)
        print("直线运动完成")
# ==================== 单轴点动  ====================
    def demo_arm_start_jogging(self, socket_fd):
        print("开始伺服上电...")
        nrc.set_servo_state(socket_fd, 1)
        nrc.set_servo_poweron(socket_fd)
        print("伺服已上电")
        time.sleep(1)

        # 点动参数
        axis = 1       # 轴号 1~6
        dir = True     # 方向 True=正 / False=负

        # 调用点动
        ret = nrc.robot_start_jogging(socket_fd, axis, dir)
        print(f"单轴点动启动返回值(ret) = {ret}")
        print("单轴点动已开始（需手动停止）")

# ==================== 停止点动====================
    def demo_arm_stop_jogging(self, socket_fd):
        axis = 1  # 要停止的轴号（必须和启动时一致）
        
        ret = nrc.robot_stop_jogging(socket_fd, axis)
        print(f"停止点动返回值(ret) = {ret}")
        print("点动已停止")

    def demo_get_all_jobfile_name(self, socket_fd):
        try:
            # 1. 初始化固定结构：4个机器人 = 一维长度固定4（匹配SDK）
            robot_count = 4
            robots_file = [[] for _ in range(robot_count)]

            # 2. 发送SDK指令
            socket_fd.send(b"JOB_GET_ALL_JOBFILE_NAME\r\n")

            # 3. 接收数据
            data = socket_fd.recv(8192).decode("utf-8").strip()
            if not data:
                return robots_file

            # 4. 解析协议
            # 示例数据格式：机器人1文件|机器人2文件|机器人3文件|机器人4文件
            # 单个机器人：file1,file2,file3
            robot_data_list = data.split("|")

            # 5. 严格赋值到4个机器人
            for i in range(min(robot_count, len(robot_data_list))):
                file_str = robot_data_list[i].strip()
                if file_str:
                    # 分割文件名 + 去空
                    file_list = [f.strip() for f in file_str.split(",") if f.strip()]
                    robots_file[i] = file_list

            # 6. 返回结果
            return robots_file

        except Exception as e:
            print(f"获取作业文件名失败: {e}")
            # 异常也返回固定4个机器人的空结构
            return [[] for _ in range(4)]
            
    def job_moveJ(self,socket_fd):
        # 创建指令
        moveCmd = nrc.MoveCmd()
        
        # 设置参数
        moveCmd.targetPosType = 1
        moveCmd.targetPosName = "P0003"
        
        # 位置向量
        pos = nrc.VectorDouble(6)
        pos[0] = 8.0
        pos[1] = 0.0
        pos[2] = 0.0
        pos[3] = 0.0
        pos[4] = 0.0
        pos[5] = 0.0
        
        moveCmd.targetPosValue = pos
        moveCmd.coord = 0
        moveCmd.velocity = 20
        moveCmd.velocitySync = 20
        moveCmd.acc = 20
        moveCmd.dec = 20
        moveCmd.pl = 5

        # 下发
        nrc.job_open(socket_fd, "TTT")
        time.sleep(1)
        ret = nrc.job_insert_moveJ(socket_fd, 1, moveCmd)
        print("执行结果：", ret)          
            # ====================== MoveL 直线运动（新增） ======================
    def job_moveL(self, socket_fd):
        moveCmd = nrc.MoveCmd()
        moveCmd.targetPosType = 1    
        moveCmd.targetPosName = "P0004"
        
        pos = nrc.VectorDouble(6)
        pos[0] = 8.0    # X
        pos[1] = 0.0    # Y
        pos[2] = 0.0    # Z
        pos[3] = 0.0    # Rx
        pos[4] = 0.0    # Ry
        pos[5] = 0.0    # Rz
        
        moveCmd.targetPosValue = pos
        moveCmd.coord = 1          # 直角坐标系
        moveCmd.velocity = 20      # 速度
        moveCmd.velocitySync = 20
        moveCmd.acc = 20
        moveCmd.dec = 20
        moveCmd.pl = 5

        nrc.job_open(socket_fd, "TTT")
        time.sleep(1)
        ret = nrc.job_insert_moveL(socket_fd, 1, moveCmd)  # 关键：moveL
        print("MoveL 执行结果：", ret)
    def job_moveC(self,socket_fd):
        # 创建指令
        moveCmd = nrc.MoveCmd()
        
        # 设置参数
        moveCmd.targetPosType = 1
        moveCmd.targetPosName = "P0005"
        
        # 位置向量
        pos = nrc.VectorDouble(6)
        pos[0] = 200
        pos[1] = 0.0
        pos[2] = 0.0
        pos[3] = 0.0
        pos[4] = 0.0
        pos[5] = 0.0
        
        moveCmd.targetPosValue = pos
        moveCmd.coord = 0
        moveCmd.velocity = 20
        moveCmd.velocitySync = 20
        moveCmd.acc = 20
        moveCmd.dec = 20
        moveCmd.pl = 5

        # 下发
        nrc.job_open(socket_fd, "TTT")
        time.sleep(1)
        ret = nrc.job_insert_moveC(socket_fd, 1, moveCmd)
        print("执行结果：", ret)          
    # ====================== 队列控制：MoveJ ======================
    def queue_moveJ(self, pos_list, socket_fd=None, coord=0, velocity=10, acc=20, dec=20, pl=0):
        """
        队列运动模式：插入 MoveJ 并发送
        :param socket_fd: 可选，优先使用传入的，没有则用实例默认的
        """
        fd = socket_fd

        pos = nrc.VectorDouble(len(pos_list))
        for i, val in enumerate(pos_list):
            pos[i] = val

        moveCmd = nrc.MoveCmd()
        moveCmd.coord = coord
        moveCmd.targetPosType = nrc.PosType_data
        moveCmd.targetPosValue = pos
        moveCmd.velocity = velocity
        moveCmd.acc = acc
        moveCmd.dec = dec
        moveCmd.pl = pl

   
        nrc.queue_motion_push_back_moveJ(fd, moveCmd)
        ret = nrc.queue_motion_get_status(fd, True)
        
        print(f"队列 MoveJ 返回值(ret) = {ret}")
        return ret
    # ====================== 队列控制：MoveC ======================
    def queue_moveC(self, pos_list, socket_fd=None, coord=0, velocity=10, acc=100, dec=100, pl=5):
        """
        队列运动模式：插入 MoveC 并发送
        :param socket_fd: 可选，优先使用传入的，没有则用实例默认的
        """
        fd = socket_fd

        pos = nrc.VectorDouble(len(pos_list))
        for i, val in enumerate(pos_list):
            pos[i] = val

        moveCmd = nrc.MoveCmd()
        moveCmd.coord = coord
        moveCmd.targetPosType = nrc.PosType_data
        moveCmd.targetPosValue = pos
        moveCmd.velocity = velocity
        moveCmd.acc = acc
        moveCmd.dec = dec
        moveCmd.pl = pl

   
        nrc.queue_motion_push_back_moveC(fd, moveCmd)
        ret = nrc.queue_motion_get_status(fd, True)
        
        print(f"队列 MoveC 返回值(ret) = {ret}")
        return ret
    def queue_moveS(self, pos_list, socket_fd=None, coord=0, velocity=10, acc=20, dec=20, pl=0):
        """
        队列运动模式：插入 MoveC 并发送
        :param socket_fd: 可选，优先使用传入的，没有则用实例默认的
        """
        fd = socket_fd

        pos = nrc.VectorDouble(len(pos_list))
        for i, val in enumerate(pos_list):
            pos[i] = val

        moveCmd = nrc.MoveCmd()
        moveCmd.coord = coord
        moveCmd.targetPosType = nrc.PosType_data
        moveCmd.targetPosValue = pos
        moveCmd.velocity = velocity
        moveCmd.acc = acc
        moveCmd.dec = dec
        moveCmd.pl = pl

   
        nrc.queue_motion_push_back_moveC(fd, moveCmd)
        ret = nrc.queue_motion_get_status(fd, True)
        
        print(f"队列 MoveS 返回值(ret) = {ret}")
        return ret
    # ======================  四元数 转 欧拉角 ======================
    def get_quat2rpy(self, qx, qy, qz, qw, socket_fd=None):
     
        # 1. 创建输入四元数 vector（长度4）
        fd = socket_fd
        quat_vec = nrc.VectorDouble(4)
        quat_vec[0] = qx
        quat_vec[1] = qy
        quat_vec[2] = qz
        quat_vec[3] = qw

        # 2. 创建输出欧拉角 vector（长度3）
        rpy_vec = nrc.VectorDouble(3)

        # 3. 调用官方接口
        ret = nrc.get_quat2rpy(fd, quat_vec, rpy_vec)

        # 4. 读取结果
        rx = rpy_vec[0]
        ry = rpy_vec[1]
        rz = rpy_vec[2]

        print(f"转换返回值 ret = {ret}")
        print(f"欧拉角 Rx={rx:.3f}, Ry={ry:.3f}, Rz={rz:.3f}")
        
        return ret, rx, ry, rz
    # ====================== 欧拉角 转 四元数 ======================
    def get_rpy2quat(self, rx, ry, rz, socket_fd=None):
        fd = socket_fd

        # 输入：欧拉角 RPY 长度 3
        rpy_vec = nrc.VectorDouble(3)
        rpy_vec[0] = rx
        rpy_vec[1] = ry
        rpy_vec[2] = rz

        # 输出：四元数 长度 4
        quat_vec = nrc.VectorDouble(4)

        # 调用接口
        ret = nrc.get_rpy2quat(fd, rpy_vec, quat_vec)

        # 取出四元数结果
        qx = quat_vec[0]
        qy = quat_vec[1]
        qz = quat_vec[2]
        qw = quat_vec[3]

        print(f"rpy2quat 返回值: {ret}")
        print(f"四元数结果: qx={qx:.3f}, qy={qy:.3f}, qz={qz:.3f}, qw={qw:.3f}")

        return ret, qx, qy, qz, qw
    #  欧拉角 转 旋转矩阵
    def get_rpy2r(self, rx, ry, rz, socket_fd=None):
        fd = socket_fd

        # 输入：欧拉角 RPY 长度 3
        rpy_vec = nrc.VectorDouble(3)
        rpy_vec[0] = rx
        rpy_vec[1] = ry
        rpy_vec[2] = rz

        # 输出：旋转矩阵 长度 9（行主序）
        r_vec = nrc.VectorDouble(9)

        # 调用官方接口
        ret = nrc.get_rpy2r(fd, rpy_vec, r_vec)

        # 取出旋转矩阵 9 个值
        r00 = r_vec[0]
        r01 = r_vec[1]
        r02 = r_vec[2]
        r10 = r_vec[3]
        r11 = r_vec[4]
        r12 = r_vec[5]
        r20 = r_vec[6]
        r21 = r_vec[7]
        r22 = r_vec[8]

        # 打印
        print(f"rpy2r 返回值: {ret}")
        print(f"旋转矩阵结果: r00={r00:.3f}, r01={r01:.3f}, r02={r02:.3f}")
        print(f"              r10={r10:.3f}, r11={r11:.3f}, r12={r12:.3f}")
        print(f"              r20={r20:.3f}, r21={r21:.3f}, r22={r22:.3f}")

        # 返回：ret + 9个矩阵值
        return ret, r00, r01, r02, r10, r11, r12, r20, r21, r22
    #位姿 转 旋转矩阵
    def get_rt2r(self, tr_matrix, socket_fd=None):
        fd = socket_fd

        # 输入：位姿矩阵 长度 16（行主序）
        tr_vec = nrc.VectorDouble(16)
        for i in range(16):
            tr_vec[i] = tr_matrix[i]

        # 输出：旋转矩阵 长度 9（行主序）
        r_vec = nrc.VectorDouble(9)

        # 调用接口
        ret = nrc.get_tr2r(fd, tr_vec, r_vec)

        # 取出旋转矩阵 9 个值
        r00 = r_vec[0]
        r01 = r_vec[1]
        r02 = r_vec[2]
        r10 = r_vec[3]
        r11 = r_vec[4]
        r12 = r_vec[5]
        r20 = r_vec[6]
        r21 = r_vec[7]
        r22 = r_vec[8]

        # 打印
        print(f"rt2r 返回值: {ret}")
        print(f"旋转矩阵结果: r00={r00:.3f}, r01={r01:.3f}, r02={r02:.3f}")
        print(f"              r10={r10:.3f}, r11={r11:.3f}, r12={r12:.3f}")
        print(f"              r20={r20:.3f}, r21={r21:.3f}, r22={r22:.3f}")

        # 返回格式ret + 9个矩阵值
        return ret, r00, r01, r02, r10, r11, r12, r20, r21, r22
    # 旋转矩阵 转 位姿矩阵
    def get_r2tr(self, r00, r01, r02, r10, r11, r12, r20, r21, r22, socket_fd=None):
        fd = socket_fd

        # 输入：旋转矩阵 长度9（行主序）
        r_vec = nrc.VectorDouble(9)
        r_vec[0] = r00
        r_vec[1] = r01
        r_vec[2] = r02
        r_vec[3] = r10
        r_vec[4] = r11
        r_vec[5] = r12
        r_vec[6] = r20
        r_vec[7] = r21
        r_vec[8] = r22

        # 输出：位姿矩阵 长度16（行主序）
        tr_res = nrc.VectorDouble(16)

        # 调用接口
        ret = nrc.get_r2tr(fd, r_vec, tr_res)

        # 取出位姿矩阵16个值
        tr00 = tr_res[0]
        tr01 = tr_res[1]
        tr02 = tr_res[2]
        tr03 = tr_res[3]
        tr10 = tr_res[4]
        tr11 = tr_res[5]
        tr12 = tr_res[6]
        tr13 = tr_res[7]
        tr20 = tr_res[8]
        tr21 = tr_res[9]
        tr22 = tr_res[10]
        tr23 = tr_res[11]
        tr30 = tr_res[12]
        tr31 = tr_res[13]
        tr32 = tr_res[14]
        tr33 = tr_res[15]

        # 打印
        print(f"r2tr 返回值: {ret}")
        print(f"位姿矩阵结果: tr00={tr00:.3f}, tr01={tr01:.3f}, tr02={tr02:.3f}, tr03={tr03:.3f}")
        print(f"              tr10={tr10:.3f}, tr11={tr11:.3f}, tr12={tr12:.3f}, tr13={tr13:.3f}")
        print(f"              tr20={tr20:.3f}, tr21={tr21:.3f}, tr22={tr22:.3f}, tr23={tr23:.3f}")
        print(f"              tr30={tr30:.3f}, tr31={tr31:.3f}, tr32={tr32:.3f}, tr33={tr33:.3f}")

        # 返回：ret + 16个位姿值
        return ret, tr00, tr01, tr02, tr03, tr10, tr11, tr12, tr13, tr20, tr21, tr22, tr23, tr30, tr31, tr32, tr33

    # # =============================================================================
    # # 1. 【7000端口专用回调函数】接收机器人实时状态（对应：robot_state_callback）
    # # =============================================================================

    # def on_robot_state_message(message):
    #     print("=" * 70)
    #     print("7000端口 收到实时状态：")
    #     print(message)
    #     print("=" * 70)

    # # --------------------------
    # # 7000端口 主函数
    # # --------------------------
    # def start_7000_robot_state_client(self, robot_ip):
    #     ip_str = str(robot_ip)
        
    #     # 连接7000端口
    #     fd7000 = nrc.connect_robot(ip_str, "7000")
    #     if fd7000 == -1:
    #         print("7000 连接失败")
    #         return -1

    #     print("7000 端口连接成功！")

    #     # ========================
    #     # 关键修复：注册回调（必须用 @staticmethod）
    #     # ========================
    #     try:
    #         ret_cb = nrc.robot_state_callback(fd7000, self.on_robot_state_message)
    #     except:
    #         ret_cb = nrc.robot_state_callback(fd7000, ArmTest.on_robot_state_message)

    #     print(f"回调注册返回值: {ret_cb}")

    #     # 构造RobotState参数
    #     param = nrc.RobotState()
    #     param.channel = 1
    #     param.stop = False
    #     param.mode = 1
    #     param.interval = 300
    #     param.ioState = False
    #     param.position = 1
    #     param.dataildmotionpos = False

    #     # 发送查询
    #     ret_state = nrc.get_robot_state(fd7000, param)
    #     print(f"get_robot_state 返回值: {ret_state}")

    #     if ret_state == 0:
    #         print("开始接收实时数据！")

    #     return fd7000

    def test_get_robot_state(self, timeout=5):
        # 连接7000
        socket_fd_7000 = nrc.connect_robot("192.0.2.13", "7000")
        if socket_fd_7000 <= 0:
            raise RuntimeError(f"7000端口连接失败: socket_fd={socket_fd_7000}")

        # 注册回调
        nrc.robot_state_callback(socket_fd_7000, robot_state_callback_func)
        print("robot_state_callback 注册成功")

        # 配置持续推送模式
        robot_state = nrc.RobotState()
        robot_state.channel = 1     
        robot_state.mode = 1        # 持续推送模式为1,单次为0
        robot_state.interval = 100  # 100ms 发一次,范围10ms到1000ms
        robot_state.position = 1    # 直角坐标
        robot_state.ioState = False

        # 启动推送
        ret = nrc.get_robot_state(socket_fd_7000, robot_state)
        print(f"get_robot_state 返回值: {ret}")
        print("持续推送已启动，开始实时接收数据...")

        # 保存socket，让连接保持不断开
        self.socket_fd_7000 = socket_fd_7000

    # ====================== 获取控制器网络配置 ======================
    def get_controller_network_config(self, socket_fd=None):
        fd = socket_fd
        
        name = "eth0"
        address = ""
        gateway = ""
        dns = ""

        ret = nrc.get_controller_network_config(fd, name, address, gateway, dns)

        # 读取字符串
        name_str = name[0] if len(name) > 0 else ""
        addr_str = address[0] if len(address) > 0 else ""
        gw_str = gateway[0] if len(gateway) > 0 else ""
        dns_str = dns[0] if len(dns) > 0 else ""

        print(f"返回值: {ret}")
        print(f"主机名: {name_str}")
        print(f"IP地址: {addr_str}")
        print(f"网关: {gw_str}")
        print(f"DNS: {dns_str}")
        
        return ret, name_str, addr_str, gw_str, dns_str
# ==============================
# 主程序
# ==============================
if __name__ == '__main__':
    arm_test = ArmTest()
    
    # 控制端口（你确认正确）
    socket_fd = nrc.connect_robot("192.0.2.13", "6001")
    print(f"6001端口连接：{socket_fd}")

    # 启动7000端口
    # arm_test.test_get_robot_state()

    # nrc.set_controller_network_config(socket_fd,"eth0","192.0.2.14","","")

    # ret =  nrc.set_default_cartesian_params(socket_fd)
    
    ret = nrc.restore_default_param_DH(socket_fd,1)
   

    print("接口返回码:", ret)
    time.sleep(5)

# if __name__ == '__main__':
#      # 建立连接
#     arm_test = ArmTest()
#     socket_fd = nrc.connect_robot("192.0.2.13", "6001")
 
#     print(socket_fd)
#         # 启动 7000 端口监听

#     ip = sys.argv[1] if len(sys.argv) > 1 else "192.0.2.13"
#     arm_test.test_get_robot_state()
#     time.sleep(5)
    # socket_fd_7000 = nrc.connect_robot("192.0.2.13", "7000")



    # arm_test.get_rpy2quat(-2.9,0.167,-0.777,socket_fd)
    # arm_test.get_quat2rpy(-0.080, 0.919, 0.365, 0.122,socket_fd)
    # arm_test.get_rpy2r(-2.9,0.167,-0.777,socket_fd)
    # arm_test.get_r2tr(0.703, 0.691, 0.166, 0.652, -0.720, 0.236, 0.283, -0.057, -0.957, socket_fd)
    # tr = [
    # 0.703, 0.691, 0.166, 0.000,
    # 0.652, -0.720, 0.236, 0.000,
    # 0.283, -0.057, -0.957, 0.000,
    # 0.000, 0.000, 0.000, 1.000
    # ]
    # arm_test.get_rt2r(tr, socket_fd )
# 
# # 打开队列模式
#     nrc.queue_motion_set_status(socket_fd, True)
#     time.sleep(2)
#     nrc.set_speed(socket_fd,80)#运行速度
#   # 运动队列movS
#     arm_test.queue_moveJ(socket_fd=socket_fd,pos_list=[60, 0.0, 0, 0, 0.0, 0.0, 0.0],coord=0)
#     # arm_test.queue_moveJ(socket_fd=socket_fd,pos_list=[230, 0.0, 244, 3.14, 0.0, 0.0, 0.0],coord=1)
#     # arm_test.queue_moveS(socket_fd=socket_fd,pos_list=[250, 0.0, 260.0, 3.14, 0.0, 0.0, 0.0],coord=1)
#     # arm_test.queue_moveS(socket_fd=socket_fd,pos_list=[300.0, 0.0, 243.0, 3.14, 0.0, 0.0, 0.0],coord=1)
#     nrc.queue_motion_send_to_controller(socket_fd,1)#发送3个队列信息

# #   运动队列movC
#     arm_test.queue_moveJ(socket_fd=socket_fd,pos_list=[230, 0.0, 244, 3.14, 0.0, 0.0, 0.0],coord=1)
#     arm_test.queue_moveC(socket_fd=socket_fd,pos_list=[250, 0.0, 260.0, 3.14, 0.0, 0.0, 0.0],coord=1)
#     arm_test.queue_moveC(socket_fd=socket_fd,pos_list=[300.0, 0.0, 243.0, 3.14, 0.0, 0.0, 0.0],coord=1)
#     nrc.queue_motion_send_to_controller(socket_fd,3)#发送3个队列信息

    # time.sleep(20)#运动时间限制
    # nrc.queue_motion_set_status(socket_fd, False)#关闭队列模式





# arm_test.demo_finger_modbus_rtu(socket_fd)


    # arm_test.demo_servoJ(socket_fd_7000)        #开始追踪，示例是从零点坐标
    
#  # 1. 创建六维力数据对象
# sensor_data = nrc.Sensor6DData()

# # 2. 调用接口获取数据
# ret = nrc.get_sensor_6d_data(socket_fd, sensor_data)

# # 3. 打印返回值 + 所有数据
# print("="*50)
# print(f"六维力获取返回值: {ret}  (0=成功)")
# print(f"传感器连接状态: {sensor_data.sensorConnected}")
# print("-"*30)
# print(f"原始 Fx: {sensor_data.fxData}")
# print(f"原始 Fy: {sensor_data.fyData}")
# print(f"原始 Fz: {sensor_data.fzData}")
# print(f"原始 Mx: {sensor_data.mxData}")
# print(f"原始 My: {sensor_data.myData}")
# print(f"原始 Mz: {sensor_data.mzData}")
# print("-"*30)
# print(f"去基线 Fx: {sensor_data.fxDataSubBase}")
# print(f"去基线 Fy: {sensor_data.fyDataSubBase}")
# print(f"去基线 Fz: {sensor_data.fzDataSubBase}")
# print(f"去基线 Mx: {sensor_data.mxDataSubBase}")
# print(f"去基线 My: {sensor_data.myDataSubBase}")
# print(f"去基线 Mz: {sensor_data.mzDataSubBase}")
# print("-"*30)
# print(f"力矩换算数据: {sensor_data.torqueConvertData}")
# print("="*50)
    
    
    # # 1. 创建笛卡尔参数结构体
    # cartesian_param = nrc.CartesianParam()

    # # 2. 赋值（按需求填写）
    # cartesian_param.maxSpeed = 100        # 最大线速度 mm/s
    # cartesian_param.maxAcc = 1000           # 最大线加速度 mm/s²
    # cartesian_param.maxDec = -4500          # 最大线减速度 mm/s²
    # cartesian_param.maxAttitudeVel = 179   # 最大姿态角速度 deg/s
    # cartesian_param.speedLimitMode = 0     # 0:位姿  1:位置
    
    # # 3. 调用 SDK 接口
    # ret = nrc.set_cartesian_params(socket_fd, cartesian_param)

    # 4. 查看结果
    # print("设置笛卡尔参数结果:", ret)

    # dh_param = nrc.RobotDHParam()
    # dh_param.L3 = 2
    # # 2. 调用 SDK 获取 DH 参数
    # # C++: RobotDHParam& param → Python 直接传对象
    # # ret = nrc.set_robot_dh_param(socket_fd, dh_param)
    # ret = nrc.get_robot_dh_param(socket_fd, dh_param)
    # # 3. 读取获取到的数据（直接 .属性 即可）
    # print("接口返回码:", ret)
    # print("===== 获取机器人 DH 参数成功 =====")
    # print("L1 =", dh_param.L1)
    # print("L2 =", dh_param.L2)
    # print("L3 =", dh_param.L3)
    # print("L4 =", dh_param.L4)
    # print("L5 =", dh_param.L5)
    # print("L6 =", dh_param.L6)
    # print("动态限制 max =", dh_param.dynamicLimit_max)
    # print("3轴方向 =", dh_param.threeAxisDirection)
    # print("正倒立模式 =", dh_param.upsideDown)


    # ret = nrc.job_run(socket_fd, "打直")
    # nrc.get_pos_reachable(socket_fd,)
#######################
    # # 1. 创建 pos 数组：长度必须是 14
    # pos = [0.0] * 14

    # # 赋值说明
    # pos[0] = 0        # [0] 坐标系 0=关节 1=直角 2=工具 3=用户
    # pos[1] = 0        # [1] 0=角度 1=弧度
    # pos[2] = 1        # [2] 形态
    # pos[3] = 0        # [3] 工具坐标序号
    # pos[4] = 0        # [4] 用户坐标序号
    # pos[5] = 0        # 备用
    # pos[6] = 0        # 备用
    # # 7~13 是点位信息（关节/直角坐标）
    # pos[7] = 0.0
    # pos[8] = 0.0
    # pos[9] = 0.0
    # pos[10] = 0.0
    # pos[11] = 0.0
    # pos[12] = 0.0
    # pos[13] = 0.0

    # # 2. 运动类型
    # movetype = "MOVJ"  # 或 "MOVL"
    
    # # 3. 调用 SDK
    # ret, result = nrc.get_pos_reachable(socket_fd, pos, movetype, False)

    # print("接口返回码:", ret)
    # print("点位是否可达:", result)
    ########################################
    # socket_fd_7000 = nrc.connect_robot("192.0.2.13", "7000")
    # arm_test.demo_finger_modbus_rtu(socket_fd)
    # ret = nrc.get_robot_state(socket_fd_7000,)
    # print(f"返回值(ret) = {ret}")
    

###################
    # arm_test.demo_servoJ(socket_fd) 

    # 1. 创建 MoveCmd 指令（SDK 自带结构体）
    # print("结果:", ret)

    # moveCmd =  nrc.MoveCmd()
    # # 2. 赋值所有必须参数（按你给的结构体属性）
    # moveCmd.targetPosType = 1          # 目标位置类型 1=关节

    # pos = nrc.VectorDouble(7)
    # pos[0] = 70.0
    # pos[1] = 0.0
    # pos[2] = 0.0
    # pos[3] = 0.0
    # pos[4] = 0.0
    # pos[5] = 0.0
    # pos[6] = 0.0
    # moveCmd.targetPosValue = pos
    # moveCmd.coord = 0                  # 坐标系
    # moveCmd.velocity = 20              # 速度
    # moveCmd.velocitySync = 20          # 速度同步
    # moveCmd.acc = 20                   # 加速度
    # moveCmd.dec = 20                   # 减速度
    # moveCmd.pl = 5                     # 平滑度
    # moveCmd.time = 0                   # 时间
    # moveCmd.toolNum = 0                # 工具号
    # moveCmd.userNum = 0                # 用户坐标系
    # moveCmd.posidtype = 0
    # moveCmd.configuration = 0
    # moveCmd.spin = 0
   

    # # 4. 插入到第几行（比如第 3 行）
    # line = 1

    # # 5. 调用 SDK 接口
    # ret = nrc.job_insert_moveS(socket_fd, line, moveCmd)

    # # 6. 查看结果
    # print("插入moveL结果:", ret)


# arm_test.demo_arm_start_jogging(socket_fd)

# time.sleep(2)  # 运动2秒

# # 2. 停止点动
# arm_test.demo_arm_stop_jogging(socket_fd)
# joint_currents = nrc.VectorDouble()

# joint_currents2= nrc.VectorDouble()


# ret = nrc.get_current_motor_current(socket_fd, joint_currents,joint_currents2)
# # 3. 打印结果
# print(f"返回值: {ret}")
# print(f"关节电流: {list(joint_currents)}")
# positioner_voltage = nrc.VectorDouble()

# joint_temperature  = nrc.VectorDouble()
# ret = nrc.get_joint_temperature(socket_fd, joint_temperature)
# # 3. 打印结果
# print(f"返回值: {ret}")
# print(f"关节温度: {list(joint_temperature)}")


