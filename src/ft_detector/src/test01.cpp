#include"ft_detector/armor.h"
#include"ft_detector/all.h"
#include"ft_detector/ftConfig.h"
#include"ft_selector/selector.h"
#include"ft_selector/x_y.h"

#include"ros/ros.h"
#include"image_transport/image_transport.h"
#include"cv_bridge/cv_bridge.h"
#include"opencv2/opencv.hpp"
#include"opencv2/highgui/highgui.hpp"
#include"sstream"
#include"sensor_msgs/CameraInfo.h"
#include"iostream"
#include"vector"

#include<std_msgs/Header.h>

#include"mutex"//用于线程安全


#include<opencv2/imgproc.hpp>

#include<std_msgs/String.h>

//tf发布
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/transform_broadcaster.h>

//四元数
#include<Eigen/Dense>         //先引用Eigen再用细致的
#include <opencv2/core/eigen.hpp>   //矩阵转四元数

#include<ros/package.h>
#include<yaml-cpp/yaml.h>

#include<dynamic_reconfigure/server.h>



class ImageConverter{
    private:
    ros::NodeHandle nh_;
    std::string value;

    image_transport::ImageTransport it_;
    char word;
    
    image_transport::Subscriber image_sub;
    ros::Subscriber info_sub;
    image_transport::Publisher image_pub;
    // image_transport::Publisher mark_pub;
    // image_transport::Publisher contours_pub;
    ros::Publisher ft_pub;
    ros::Publisher image_ft_pub;

    ros::Subscriber selector_ft_sub;
    std::string selector_ft_topic;

    struct PnpPoints{
        ft_selector::x_y TL,TR,BR,BL;
    };


    

    double fx ,fy , cx , cy ,img_height ,img_width;
    cv::Mat K;
    cv::Mat D;

    bool camera_info = false;

    //缓存最新的camera_info
    sensor_msgs::CameraInfo::ConstPtr latest_info_;
    std::mutex info_mutex_;

    tf2_ros::TransformBroadcaster tf_broadcaster_;

    struct ArmorResult {
        double x_center;
        Eigen::Quaterniond q;
        cv::Mat tvec;
        int armor_id;
    };

    std::vector<ArmorResult> results;

    std::map<int, ros::Time> last_published_stamp_;//上一次发布时间的变量

    int queue_size; 

    int Light_red1_top_H ;
    int Light_red1_bottom_H; 
    int Light_red1_top_S ;
    int Light_red1_bottom_S;
    int Light_red1_top_V ;
    int Light_red1_bottom_V;

    int Light_red2_top_H;
    int Light_red2_bottom_H;
    int Light_red2_top_S ;
    int Light_red2_bottom_S;
    int Light_red2_top_V;
    int Light_red2_bottom_V;

    int Light_blue_top_H;
    int Light_blue_bottom_H;
    int Light_blue_top_S;
    int Light_blue_bottom_S;
    int Light_blue_top_V;
    int Light_blue_bottom_V;

    int Light_orange1_top_H;
    int Light_orange1_bottom_H;
    int Light_orange1_top_S;
    int Light_orange1_bottom_S;
    int Light_orange1_top_V;
    int Light_orange1_bottom_V;

    double hull_area_Top;
    double solidity_top;

    double Light_area_top;
    double Light_area_Bottom;

    float rect_area_Bottom;
    double fill_ratio_Bottom;

    double rate_Light_Top;
    double rate_Light_Bottom;

    float rate_armor_Top;
    float rate_armor_Bottom;

    float dis_angle_Top;

    float vertical_distance_Top;

    double rate_light_small_Top;

    double Light_WIDTH_small;
    double Light_WIDTH_large;
    double Light_Height_small;
    double Light_Height_large;

    double width_min;
    double height_min;


    void ImageCallback(const sensor_msgs::ImageConstPtr& msg);
    void CameraCallback(const sensor_msgs::CameraInfo& msg);
    void dyCallback(ft_detector::ftConfig &config,uint32_t level);
    void poseCallback (const Eigen::Quaterniond &q , const cv::Mat& tvec ,ros::Time stamp,int index);
    void selectorCallback(const ft_selector::selector::ConstPtr& msg);
    dynamic_reconfigure::Server<ft_detector::ftConfig>* server_;

    //test03
    PnpPoints pnp;
    std::vector<PnpPoints> pnplist;
    std::vector <cv::Point3d> object_points;
    cv::Mat rvec,tvec;
    bool solvepnp =false;

    public:
    std::vector<cv::Point2d> img_points{
    {pnp.TL.x, pnp.TL.y},
    {pnp.TR.x, pnp.TR.y},
    {pnp.BR.x, pnp.BR.y},
    {pnp.BL.x, pnp.BL.y}
};
    ImageConverter(ros::NodeHandle& nh):nh_("~"),it_(nh_){
        //读
        std::string file_path = ros::package::getPath("ft_detector") + "/config/yaml.yaml";
    
        YAML::Node config = YAML::LoadFile(file_path);
        YAML::Node det = config["ft_detector_node"];

    //读
  
    std::string image_topic = det["image_topic"].as<std::string>();
    std::string info_topic = det["info_topic"].as<std::string>();
    std::string pub_topic = det["pub_topic"].as<std::string>();
    std::string image_ft_topic = det["image_ft_topic"].as<std::string>();
    std::string ft_topic = det["ft_topic"].as<std::string>();


    queue_size = det["queue_size"].as<int>();
    word = det["word"].as<char>();

    Light_red1_top_H = det["Light_red1"]["top_H"].as<int>();
    Light_red1_bottom_H = det["Light_red1"]["bottom_H"].as<int>();
    Light_red1_top_S = det["Light_red1"]["top_S"].as<int>();
    Light_red1_bottom_S = det["Light_red1"]["bottom_S"].as<int>();
    Light_red1_top_V = det["Light_red1"]["top_V"].as<int>();
    Light_red1_bottom_V = det["Light_red1"]["bottom_V"].as<int>();

    Light_red2_top_H = det["Light_red2"]["top_H"].as<int>();
    Light_red2_bottom_H= det["Light_red2"]["bottom_H"].as<int>();
    Light_red2_top_S = det["Light_red2"]["top_S"].as<int>();
    Light_red2_bottom_S = det["Light_red2"]["bottom_S"].as<int>();
    Light_red2_top_V = det["Light_red2"]["top_V"].as<int>();
    Light_red2_bottom_V = det["Light_red2"]["bottom_V"].as<int>();

    Light_blue_top_H = det["Light_blue"]["top_H"].as<int>();
    Light_blue_bottom_H = det["Light_blue"]["bottom_H"].as<int>();
    Light_blue_top_S = det["Light_blue"]["top_S"].as<int>();
    Light_blue_bottom_S = det["Light_blue"]["bottom_S"].as<int>();
    Light_blue_top_V = det["Light_blue"]["top_V"].as<int>();
    Light_blue_bottom_V = det["Light_blue"]["bottom_V"].as<int>();

    Light_orange1_top_H = det["Light_orange1"]["top_H"].as<int>();
    Light_orange1_bottom_H = det["Light_orange1"]["bottom_H"].as<int>();
    Light_orange1_top_S = det["Light_orange1"]["top_S"].as<int>();
    Light_orange1_bottom_S = det["Light_orange1"]["bottom_S"].as<int>();
    Light_orange1_top_V = det["Light_orange1"]["top_V"].as<int>();
    Light_orange1_bottom_V = det["Light_orange1"]["bottom_V"].as<int>();

    hull_area_Top = det["hull_area_Top"].as<double>();
    solidity_top = det["solidity_top"].as<double>();

    Light_area_top = det["Light_area_top"].as<double>();
    Light_area_Bottom = det["Light_area_Bottom"].as<double>();

    rect_area_Bottom = det["rect_area_Bottom"].as<float>();
    fill_ratio_Bottom = det["fill_ratio_Bottom"].as<double>();

    rate_Light_Top = det["rate_Light_Top"].as<double>();
    rate_Light_Bottom = det["rate_Light_Bottom"].as<double>();

    rate_armor_Top = det["rate_armor_Top"].as<float>();
    rate_armor_Bottom = det["rate_armor_Bottom"].as<float>();

    dis_angle_Top = det["dis_angle_Top"].as<float>();

    vertical_distance_Top = det["vertical_distance_Top"].as<float>();

    rate_light_small_Top = det["rate_light_small_Top"].as<double>();

    Light_WIDTH_small = det["Light_WIDTH_small"].as<double>();
    Light_WIDTH_large = det["Light_WIDTH_large"].as<double>();
    Light_Height_small = det["Light_Height_small"].as<double>();
    Light_Height_large = det["Light_Height_large"].as<double>();

    width_min = det["width_min"].as<double>();
    height_min = det["height_min"].as<double>();
        server_ = new dynamic_reconfigure::Server<ft_detector::ftConfig>(nh_);

        //绑定回调
        dynamic_reconfigure::Server<ft_detector::ftConfig>::CallbackType f;

        //用boost：：bind把自定义dynamic函数绑定上去
        f = boost::bind(&ImageConverter::dyCallback,this,_1,_2);
        server_ ->setCallback(f);//设置给服务器，调用指定的值

        //读取参数
        nh_.param<std::string>("image_topic",image_topic,"/hk_camera/image_raw");
        nh_.param<std::string>("info_topic",info_topic,"/hk_camera/camera_info");
        nh_.param<std::string>("pub_topic",pub_topic,"/ft/debug/image");
        nh_.param<std::string>("ft_topic",ft_topic,"/ft/detection");
        nh_.param<std::string>("image_ft_topic",image_ft_topic,"/ft/debug/image");
        // nh_.param<std::string>("mark_topic",mark_topic,"/ft/debug/mask_image");
        // nh_.param<std::string>("contours_topic",contours_topic,"/ft/debug/contours_image");
        nh_.param<std::string>("selector_ft_topic",selector_ft_topic,"/ft/select");

        image_sub = it_.subscribe(image_topic,queue_size,&ImageConverter::ImageCallback,this);
        info_sub = nh_.subscribe(info_topic,queue_size,&ImageConverter::CameraCallback,this);
        selector_ft_sub = nh_.subscribe(selector_ft_topic,queue_size,&ImageConverter::selectorCallback,this);


        image_pub = it_.advertise(pub_topic,queue_size);
        ft_pub = nh_.advertise<ft_detector::all>(ft_topic,queue_size);
        image_ft_pub = nh_.advertise<sensor_msgs::Image>(image_ft_topic,queue_size);

        // mark_pub = it_.advertise(mark_topic,1);
        // contours_pub = it_.advertise(contours_topic,1);
        
    }

};   

    void ImageConverter::selectorCallback(const ft_selector::selector::ConstPtr& msg){
        
        for(size_t i =0;i< msg->TL.size();i++){
            pnp.TL.x = msg->TL[i].x;
            pnp.TL.y = msg->TL[i].y;

            pnp.TR.x = msg->TR[i].x;
            pnp.TR.y = msg->TR[i].y;

            pnp.BR.x = msg->BR[i].x;
            pnp.BR.y = msg->BR[i].y;

            pnp.BL.x = msg->BL[i].x;
            pnp.BL.y = msg->BL[i].y;
            pnplist.push_back(pnp);
        }
    }



    void ImageConverter::dyCallback(ft_detector::ftConfig &dyconfig,uint32_t level){
        Light_red1_top_H = dyconfig.Light_red1_top_H;
        Light_red1_bottom_H = dyconfig.Light_red1_bottom_H;
        Light_red1_top_S = dyconfig.Light_red1_top_S;
        Light_red1_bottom_S = dyconfig.Light_red1_bottom_S;
        Light_red1_top_V = dyconfig.Light_red1_top_V;
        Light_red1_bottom_V = dyconfig.Light_red1_top_V;
        Light_red2_top_H = dyconfig.Light_red2_top_H;
        Light_red2_bottom_H = dyconfig.Light_red2_bottom_H;
        Light_red2_top_S = dyconfig.Light_red2_top_S;
        Light_red2_bottom_S = dyconfig.Light_red2_bottom_S;
        Light_red2_top_V = dyconfig.Light_red2_top_V;
        Light_red2_bottom_V = dyconfig.Light_red2_bottom_V;
        Light_blue_top_H = dyconfig.Light_blue_top_H;
        Light_blue_bottom_H = dyconfig.Light_blue_bottom_H;
        Light_blue_top_S = dyconfig.Light_blue_top_S;
        Light_blue_bottom_S = dyconfig.Light_blue_bottom_S;
        Light_blue_top_V = dyconfig.Light_blue_top_V;
        Light_blue_bottom_V = dyconfig.Light_blue_bottom_V;
        Light_orange1_top_H = dyconfig.Light_orange1_top_H;
        Light_orange1_bottom_H = dyconfig.Light_orange1_bottom_H;
        Light_orange1_top_S = dyconfig.Light_orange1_top_S;
        Light_orange1_bottom_S = dyconfig.Light_orange1_bottom_S;
        Light_orange1_top_V = dyconfig.Light_orange1_top_V;
        Light_orange1_bottom_V = dyconfig.Light_orange1_bottom_V;
        Light_area_top = dyconfig.Light_area_top ;
        Light_area_Bottom = dyconfig.Light_area_Bottom;
        rate_armor_Top = dyconfig.rate_armor_Top;
        rate_armor_Bottom = dyconfig.rate_armor_Bottom;
        rect_area_Bottom = dyconfig.rect_area_Bottom;
        fill_ratio_Bottom = dyconfig.fill_ratio_Bottom;
        vertical_distance_Top = dyconfig.vertical_distance_Top;
        hull_area_Top = dyconfig.hull_area_Top;
        solidity_top = dyconfig.solidity_top;

        rate_light_small_Top = dyconfig.rate_light_small_Top;


        rate_Light_Top = dyconfig.rate_Light_Top;
        rate_Light_Bottom = dyconfig.rate_Light_Bottom;

        dis_angle_Top = dyconfig.dis_angle_Top;
    }



    

       Eigen::Quaterniond matToQuat(const cv::Mat& R){

        Eigen::Matrix3d m;
        cv::cv2eigen(R,m);
        //矩阵构造四元数；
        Eigen::Quaterniond q(m);   //必须单位化
        q.normalize();
        return q;
        
    }




    void ImageConverter::ImageCallback(const sensor_msgs::ImageConstPtr& msg){
        //检验


        ROS_INFO("Received image,encoding:%s",msg->encoding.c_str());

        ros::Time stamp = msg->header.stamp;
        std::string frame_id = msg->header.frame_id;
        
        cv_bridge::CvImageConstPtr cv_ptr;

        try{
            cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
         }
    
        catch(cv_bridge::Exception& e)
        {
            ROS_ERROR("cv_bridge exception:%s",e.what());
            return;
        }

        cv::Mat img;
    
        bool test = false;

        {
        //把锁缩小到仅读取标定参数的瞬间
        std::lock_guard<std::mutex>lock(info_mutex_);
        test = camera_info;
        }

            if (test)
            {
                cv::undistort(cv_ptr->image,img,K,D);
            }
            else{
                img = cv_ptr->image.clone();
            }

        //需要将 cv::Mat 转回 ROS 消息
        cv_bridge::CvImage out_cv_img;
        out_cv_img.header = msg->header; // 保留原始 header 的时间戳和 frame_id
        out_cv_img.encoding = sensor_msgs::image_encodings::BGR8;
        out_cv_img.image = img;
        image_pub.publish(out_cv_img.toImageMsg());

        cv::Mat frame = img;
        cv::Mat hsv,mask,res;
        cv::Mat mask1,mask2,red_mask,res1;
        cv::Mat mask_final;
        cv::Mat mask_orange;
        cv::Mat mask_0;

        cv::cvtColor(frame,hsv,cv::COLOR_BGR2HSV);

        cv::Scalar lower_red1(Light_red1_bottom_H,Light_red1_bottom_S,Light_red1_bottom_V);
        cv::Scalar upper_red1(Light_red1_top_H,Light_red1_top_S,Light_red1_top_V);

        cv::Scalar lower_red2(Light_red2_bottom_H,Light_red2_bottom_H,Light_red2_bottom_V);
        cv::Scalar upper_red2(Light_red2_top_H,Light_red2_top_S,Light_red2_top_V);

        cv::Scalar lower_orange1(Light_orange1_bottom_H,Light_orange1_bottom_S,Light_orange1_bottom_V);
        cv::Scalar upper_orange1(Light_orange1_top_H,Light_orange1_top_S,Light_orange1_top_V);


        cv::Scalar lower_blue(Light_blue_bottom_H,Light_blue_bottom_S,Light_blue_bottom_V);
        cv::Scalar upper_blue(Light_blue_top_H,Light_blue_top_S,Light_blue_top_V);

        cv::inRange(hsv,lower_blue,upper_blue,mask);
        cv::inRange(hsv,lower_red1,upper_red1,mask1);
        cv::inRange(hsv,lower_red2,upper_red2,mask2);
        cv::inRange(hsv,lower_orange1,upper_orange1,mask_orange);


        cv::bitwise_or(mask1,mask2,red_mask);
        cv::bitwise_or(red_mask,mask,mask_0);
        cv::bitwise_or(mask_0,mask_orange,mask_final);
        cv::bitwise_and(frame,frame,res,mask_final);

        // cv_bridge::CvImage out_mark_img;
        // out_mark_img.header = msg->header;
        // out_mark_img.encoding =sensor_msgs::image_encodings::BGR8;
        // out_mark_img.image = res;
        // mark_pub.publish(out_mark_img.toImageMsg());

        cv::Mat dst;

        ///// 1. 先用小核中值滤波消除掩码里的椒盐噪点
        // 注意：为了防止原地操作引起问题，这里用临时变量过渡
        cv::Mat temp_mask;
        if (mask_final.channels() == 3) {
                cv::cvtColor(mask_final, mask_final, cv::COLOR_BGR2GRAY); 
        // 强制转单通道，防患未然
        }
        cv::medianBlur(mask_final, temp_mask, 3);
        // 安全判断：如果掩膜全黑或为空，直接跳过后续处理
        if (temp_mask.empty() || cv::countNonZero(temp_mask) == 0) {
                ROS_WARN("Mask is empty, skip morphology.");
        }


        // 2. 开运算：去除孤立反光噪点
        cv::Mat cleaned_mask;
        cv::Mat kernel_open = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(temp_mask, cleaned_mask, cv::MORPH_OPEN, kernel_open);
        // 3. 闭运算：连接断裂灯条
       
        cv::Mat kernel_close = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(10, 10)); 
        cv::morphologyEx(cleaned_mask, cleaned_mask, cv::MORPH_CLOSE, kernel_close);

   //修复 之前的dst完全是空的，这里给它赋值：把清理后的掩码膨胀连通
    cv::Mat kernel_dilate = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(15, 15));
    cv::dilate(cleaned_mask, dst, kernel_dilate);

        // 4. 将清理后的掩膜赋值回 mask_final（如果你后续还要用 mask_final）
        mask_final = cleaned_mask.clone(); 
        // 5. 找轮廓
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(mask_final, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        cv::Mat result_img = img.clone();

        //一开始用split拆分，会发现很容易受环境的影响，后面改成提取mask但是单通道无法直接转换
cv::Mat result_img_1 = img.clone();
cv::Mat copy = mask_final.clone();

// 1. 确保 mask 是单通道
if (copy.channels() != 1) {
    cv::cvtColor(copy, copy, cv::COLOR_BGR2GRAY);
}
// 2. 使用 mask 提取原始图像中的感兴趣区域 (ROI) 像素
// 方法：计算原始图像在 mask 非零区域的均值
cv::Scalar mean_bgr = cv::mean(result_img_1,copy); 

double B = mean_bgr[0];
double G = mean_bgr[1];
double R = mean_bgr[2];

// 3. 增加鲁棒性判断：不仅比较 R 和 B，还要看饱和度或差值
// 红色特征：R 远大于 B 和 G
// 蓝色特征：B 远大于 R 和 G

double diff_rb = R - B;
bool red = false;
if (diff_rb > 10) { 
    // 红色分量显著高于蓝色
    ROS_INFO("Light is RED\n");
    red = true;
} 
else if (diff_rb < -10) { 
    // 蓝色分量显著高于红色
    ROS_INFO("Light is BLUE\n");
} 
else {
    // 差值太小，可能是白色、灰色或噪声
    ROS_INFO("Color Unclear\n");
}



        std::vector<cv::RotatedRect> Light_bars;


        //由于卡顿：提取声明；
        cv::Mat mask_roi;

        for (size_t i = 0;i < contours.size();i++){

            double area = cv::contourArea(contours[i]);
            if (area < 20) 
            continue; 

            // ：凸度过滤
            std::vector<cv::Point> hull;
            cv::convexHull(contours[i], hull);
            double hull_area = cv::contourArea(hull);

            if (hull_area < hull_area_Top) 
            continue;
            double solidity = area / hull_area;

            if (solidity < solidity_top) 
            continue; 

        
            cv::RotatedRect rect = cv::minAreaRect(contours[i]);

            cv::Rect rect_box = rect.boundingRect();

             // --- 新增的安全保护：把矩形限制在图像边界内 ---
             // 1. 防止 x 或 y 为负数
             rect_box.x = std::max(0, rect_box.x);
             rect_box.y = std::max(0, rect_box.y);
             // 2. 防止宽度或高度超出图像右下角边界
             rect_box.width = std::min(dst.cols - rect_box.x, rect_box.width);
             rect_box.height = std::min(dst.rows - rect_box.y, rect_box.height);
             // 3. 再次检查裁剪区域是否有效（防止宽高为0或负数）
             if (rect_box.width <= 0 || rect_box.height <= 0) {
                continue;
            }

    
            mask_roi = dst(rect_box);
            int white_pixels = cv::countNonZero(mask_roi);
        
            
            float angle = rect.angle;
            float width = rect.size.width;
            float height = rect.size.height;

            if(area < Light_area_Bottom  || area > Light_area_top){
                continue;
            }

            if(width <width_min ||height < height_min)
            continue;

            //ai建议：height不一定一直大于width
            if(width > height){
                std::swap(width,height);
            }

            //填充率过滤
            
            float rect_area = width * height;
            if (rect_area < rect_area_Bottom) 
            continue;
            double fill_ratio = area / rect_area;

            if (fill_ratio < fill_ratio_Bottom) 
            continue;


            double rate = height / width;

                if(rate< rate_Light_Bottom || rate > rate_Light_Top)
                continue;

                // ROS_INFO("Contour: area=%.2f, w=%.2f, h=%.2f, rate=%.2f, angle=%.2f",area, width, height, height/width, angle);

            //绿色筛选框
                // cv::Scalar draw_color = cv::Scalar(0,255,0);

                // //获取矩阵的四个顶点

                // std::vector<std::vector<cv::Point>> boxContours(1);
                // cv::Point2f vertices[4];
                // rect.points(vertices);

                // //     for (int n = 0;n<4;n++){
                // //         boxContours[0].push_back(cv::Point(cvRound(vertices[n].x),cvRound(vertices[n].y)));
                // //     }
                // //     std::vector<std::vector<cv::Point>> boxContours1(1,boxContours[0]);
                    
                // //     cv::drawContours(result_img,boxContours,-1,draw_color,2);
                // //     //绘制轮廓，线绿色，宽2

                // // }
                  

                Light_bars.push_back(rect);

        }
                std::vector<cv::Point2f> centers_final_last;

                int armor_id = 0;

                std::set<size_t> used_light_bar_ids;
               
                bool large = false;

                std::vector<ImageConverter::ArmorResult> results;

                for(size_t i = 0;i < Light_bars.size();i++){
                    if(used_light_bar_ids.count(i)) 
                    continue;

                    for(size_t j = i+1;j < Light_bars.size();j++){
                        if(used_light_bar_ids.count(j))
                        continue;

                        //；两个灯条中心
                        cv::Point2f center1 = Light_bars[i].center;
                        cv::Point2f center2 = Light_bars[j].center;
                        //两个等条的旋转矩形信息
                        cv::RotatedRect rect1 = Light_bars[i];
                        cv::RotatedRect rect2 = Light_bars[j];

                        //两个灯条筛选出长宽之后，找最短的长度
                        float height_light_1 = std::max(rect1.size.width,rect1.size.height);
                        float height_light_2 = std::max(rect2.size.width,rect2.size.height);
                        float min_height = std::min (height_light_1,height_light_2);

                        //两个灯条之间的距离
                        float distance = std::sqrt((center1.x-center2.x)*(center1.x-center2.x)+(center1.y-center2.y)*(center1.y-center2.y));

                        //装甲板的长和灯条宽度比值
                        double rate_light_1 = distance / min_height;

                        if(rate_light_1 < rate_armor_Bottom || rate_light_1 > rate_armor_Top)
                        continue;

                        //灯条角度
                        float angle_light_1 = rect1.angle;
                        float angle_light_2 = rect2.angle;

                        if(angle_light_1 < -45)
                        angle_light_1 += 90;
                        
                        if(angle_light_2 < -45)
                        angle_light_2 += 90;

                        float dis_angle = abs(angle_light_1 - angle_light_2);
                        
                        if(dis_angle > dis_angle_Top)
                        continue;
                        

                        //装甲板的水平距离和数值长度
                        float horizontal_distance = std::abs(center1.x - center2.x);
                        float vertical_distance = std::abs(center1.y - center2.y);

                        //补充：查y轴偏离
                        if(vertical_distance >vertical_distance_Top)
                        continue;

                        if(horizontal_distance < vertical_distance)
                        continue;

                        
                        //计算装甲板中心
                        cv::Point2f center_final((center1.x+center2.x)/2,(center1.y+center2.y)/2);

                        cv::Point2f center_point = (center1 + center2)/2.0;

                        centers_final_last.push_back(center_final); //把后者信息赋给前者、


                        

                        double  center_height = (height_light_1 + height_light_2)/2;
                        double  center_width = distance;
                        double  center_angle = (angle_light_1 + angle_light_2)/2;

                

                        // 构造装甲板的旋转矩形//2D


                        cv::RotatedRect ban_rect (center_point,cv::Size2f(center_width,center_height),center_angle);

                        cv::Point2f ban_vertices[4];
                        ban_rect.points(ban_vertices);


                       
                       
                        int TL=0,TR=0,BR=0,BL=0;
                        
                        double a=ban_vertices[0].x+ban_vertices[0].y;
                        double b=ban_vertices[0].x-ban_vertices[0].y;
                        double c=ban_vertices[0].x+ban_vertices[0].y;
                        double d=ban_vertices[0].x-ban_vertices[0].y;
                        

                        for(int i = 0; i < 4; i++){
                            double add = ban_vertices[i].x+ban_vertices[i].y;
                            double diff =ban_vertices[i].x-ban_vertices[i].y;
                        
                            //左上 -x -y；
                            if(add<a){
                                a =add;
                                TL = i;
                            }

                            //右上  +x，-y；
                            if(diff > b){
                                b = diff;
                                TR = i;
                            }

                            //BR +x +y
                            if(add >c){
                                c = add;
                                BR = i;
                            }

                            //-x,+y;
                            if(diff <d){
                                d = diff;
                                BL = i;
                            }

                        }

                
            if(word == 'a'){
                img_points={
                    {ban_vertices[TL].x,ban_vertices[TL].y},
                    {ban_vertices[TR].x,ban_vertices[TR].y},
                    {ban_vertices[BR].x,ban_vertices[BR].y},
                    {ban_vertices[BL].x,ban_vertices[BL].y}
                };
            }                
  
                        double Light_WIDTH ;
                        double Light_HEIGHT;
                    
                        if(rate_light_1 <= rate_light_small_Top){
                            for(int i =0 ;i<4;i++){
                            cv::line(result_img,cv::Point2f(ban_vertices[i]),cv::Point2f(ban_vertices[(i+1)%4]),cv::Scalar(0,255,0),3);
                        }
                        Light_WIDTH = Light_WIDTH_small;
                        Light_HEIGHT = Light_Height_small;
                        
                        // ROS_INFO("Small armor plate detected");
                    }
                        else {
                        for(int i =0 ;i<4;i++){
                
                            cv::line(result_img,cv::Point2f(ban_vertices[i]),cv::Point2f(ban_vertices[(i+1)%4]),cv::Scalar(0,0,255),3);
                        }
                        Light_WIDTH = Light_WIDTH_large;
                        Light_HEIGHT = Light_Height_large;
                        large = true;
                        // ROS_INFO("Large armor plate detected");
                    }
            

// 安全读取并校验相机内参
cv::Mat local_K, local_D;
bool local_camera_info = false;
{
    std::lock_guard<std::mutex> lock(info_mutex_);
    local_K = K.clone();
    local_D = D.clone();
    local_camera_info = camera_info;
}
             

                    //pnp 位姿解算


                    object_points = {//板子四个点
                        {-Light_WIDTH/2,-Light_HEIGHT/2,0},
                        {Light_WIDTH/2,-Light_HEIGHT/2,0},
                        {Light_WIDTH/2,Light_HEIGHT/2,0},
                        {-Light_WIDTH/2,Light_HEIGHT/2,0}
                    };

                          
                    if(local_camera_info){
                        solvepnp = cv::solvePnP(object_points,img_points,local_K,local_D,rvec,tvec,false,cv::SOLVEPNP_IPPE);

        // 【关键】只有PnP成功才继续后续逻辑，否则直接跳过当前装甲板
    if(!solvepnp || rvec.empty() || tvec.empty() || tvec.total() != 3){
        ROS_WARN_THROTTLE(1.0, "PnP solve failed, skip this armor");
        continue;
    }
                    std::vector<cv::Point2d> object_1_points;
                    std::vector<cv::Point3d> test_point_test01{
                        {0.03,0,0},
                        {0,0.03,0},
                        {0,0,0.03},
                    };

                    if(solvepnp){
                    cv::projectPoints(test_point_test01,rvec,tvec,local_K,local_D,object_1_points);
                    }

                    // 从中心点画三轴，直观展示位姿
                        if(object_1_points.size() == 3){
                            cv::line(result_img, center_point, object_1_points[0], cv::Scalar(0,0,255), 2); 
                            cv::line(result_img, center_point, object_1_points[1], cv::Scalar(0,255,0), 2); 
                            cv::line(result_img, center_point, object_1_points[2], cv::Scalar(255,0,0), 2); 

                }
                sensor_msgs::ImagePtr msg_img;
                cv::Mat debug_img = result_img.clone();
                msg_img = cv_bridge::CvImage(msg -> header,"bgr8",debug_img).toImageMsg();
                image_ft_pub.publish(msg_img);

                cv::Mat R;
                cv::Rodrigues(rvec,R);

        // 过滤旋转矩阵中的NaN值，避免生成无效四元数
    if(cv::countNonZero(R != R) > 0){
        ROS_WARN_THROTTLE(1.0, "Rotation matrix contains NaN, skip this armor");
        continue;
    }


                Eigen::Quaterniond q = matToQuat(R);
                q.normalized();//只做一次归一化

                ImageConverter::ArmorResult res;
                res.x_center = center_point.x;

                res.q = q; 
                res.tvec = tvec.clone();

                res.armor_id = i;

                results.push_back(res);
                //ROS_INFO("Quat: x=%.3f, y=%.3f, z=%.3f, w=%.3f", q.x(), q.y(), q.z(), q.w());

                // 【新增】标记这两个灯条已被占用，不能再参与其他配对
                used_light_bar_ids.insert(i);
                used_light_bar_ids.insert(j);
                
                
            }

        }

    

            
}

if(word == 'b'){
    cv::Mat local_K = K.clone();
    cv::Mat local_D = D.clone();
    bool local_camera_info = false;


for(size_t k =0;k<pnplist.size();k++){
    img_points={
        {pnplist[k].TL.x,pnplist[k].TL.y},
        {pnplist[k].TR.x,pnplist[k].TR.y},
        {pnplist[k].BR.x,pnplist[k].BR.y},
        {pnplist[k].BL.x,pnplist[k].BL.y}
        };

    if(local_camera_info){
        solvepnp = cv::solvePnP(object_points,img_points,local_K,local_D,rvec,tvec,false,cv::SOLVEPNP_IPPE);
        
        // 【关键】只有PnP成功才继续后续逻辑，否则直接跳过当前装甲板
    if(!solvepnp || rvec.empty() || tvec.empty() || tvec.total() != 3){
        ROS_WARN_THROTTLE(1.0, "PnP solve failed, skip this armor");
        continue;
    }

    cv::Mat R;
    cv::Rodrigues(rvec,R);

    // 过滤旋转矩阵中的NaN值，避免生成无效四元数
    if(cv::countNonZero(R != R) > 0){
        ROS_WARN_THROTTLE(1.0, "Rotation matrix contains NaN, skip this armor");
        continue;
    }

    cv::Point2f center_points_b;
    for(int q = 0;q<4;q++){
    center_points_b.x += img_points[q].x; 
    center_points_b.y += img_points[q].y;
    }
    center_points_b.x = center_points_b.x/4;
    center_points_b.y = center_points_b.y/4;

    for(int i = 0 ;i<4;i++){
        cv::line(result_img,img_points[i],img_points[(i+1)%4],cv::Scalar(0,255,0));
    }

    sensor_msgs::ImagePtr msg_img;
    cv::Mat debug_img = result_img.clone();
    msg_img = cv_bridge::CvImage(msg -> header,"bgr8",debug_img).toImageMsg();
    image_ft_pub.publish(msg_img);

            Eigen::Quaterniond q = matToQuat(R);
            q.normalized();//只做一次归一化

            ImageConverter::ArmorResult res;
            res.x_center = center_points_b.x;
            res.q = q; 
            res.tvec = tvec.clone();
            res.armor_id = k;

            results.push_back(res);
        
        }  
        else
        break;   
    
    }
}




    ft_detector::all all1_msg;
    all1_msg.header.stamp = msg -> header.stamp;
    all1_msg.header.frame_id = "camera_optical_frame";


    std::sort(results.begin(), results.end(), [](const ArmorResult& a, const ArmorResult& b) {
        return a.x_center < b.x_center;
    });

    for(size_t i = 0;i<results.size();i++){
        ft_detector::armor single_msg;
        single_msg.id ="armor "+std::to_string(i);
        if(large){
            single_msg.is_large_armor = true;
        }
        if(red){
            single_msg.is_red = true;
        }
    // 你漏了
    single_msg.Pose.position.x = results[i].tvec.at<double>(0, 0);
    single_msg.Pose.position.y = results[i].tvec.at<double>(1, 0);
    single_msg.Pose.position.z = results[i].tvec.at<double>(2, 0);

        single_msg.Pose.orientation.x = results[i].q.x();
        single_msg.Pose.orientation.y = results[i].q.y();
        single_msg.Pose.orientation.z = results[i].q.z();
        single_msg.Pose.orientation.w = results[i].q.w();

        all1_msg.armors.push_back(single_msg);

        poseCallback(results[i].q,results[i].tvec, msg->header.stamp,results[i].armor_id);
        
    }
    //ROS_INFO("Reached publish step, size: %zu", all1_msg.armors.size());
    ft_pub.publish(all1_msg);

        // cv_bridge::CvImage out_contour_img;
        // out_contour_img.header = msg -> header;
        // out_contour_img.encoding = sensor_msgs::image_encodings::BGR8;
        // out_contour_img.image = result_img;
        // image_pub.publish(out_contour_img.toImageMsg());
    }


    


    struct posedata{
        
        std::string frame_id;
    };

    void ImageConverter::poseCallback (const Eigen::Quaterniond& q , const cv::Mat& tvec ,ros::Time stamp,int index){

        // 过滤重复时间戳，完全相同的TF直接跳过不发布
    if (last_published_stamp_.count(index) && last_published_stamp_[index] == stamp) {
        return;
    }
    last_published_stamp_[index] = stamp;

    // 【新增】tvec合法性检查，彻底杜绝越界崩溃
    if(tvec.empty() || tvec.total() != 3 || tvec.type() != CV_64F){
        ROS_WARN_THROTTLE(1.0, "Invalid tvec in poseCallback, skip armor_%d TF", index);
        return;
    }

        static tf2_ros::TransformBroadcaster br;//激活
        geometry_msgs::TransformStamped transformstamped;//通信对象；

        transformstamped.header.stamp = stamp;
        transformstamped.header.frame_id = "camera_optical_frame";
        
        transformstamped.child_frame_id = "armor_" + std::to_string(index);

        //tvec
        transformstamped.transform.translation.x = tvec.at<double>(0);
        transformstamped.transform.translation.y = tvec.at<double>(1);
        transformstamped.transform.translation.z = tvec.at<double>(2);

        //四元数
        transformstamped.transform.rotation.w = q.w();
        transformstamped.transform.rotation.x = q.x();
        transformstamped.transform.rotation.y = q.y();
        transformstamped.transform.rotation.z = q.z();

        // ROS_INFO("tvec:x=%.3f,y=%.3f,z=%.3f",tvec.at<double>(0),tvec.at<double>(1),tvec.at<double>(2));
        
        br.sendTransform(transformstamped);

    }





    void ImageConverter::CameraCallback(const sensor_msgs::CameraInfo& msg)
    {
        std::lock_guard<std::mutex>lock(info_mutex_);

        K = cv::Mat(3,3,CV_64F,(void*)msg.K.data()).clone();

        D = cv::Mat(msg.D.size(),1,CV_64F , (void*)msg.D.data()).clone();


        camera_info = true;

    }




    int main(int argc,char** argv){
        setlocale(LC_CTYPE,"zh_CN.utf8");

        ros::init(argc,argv,"ft_detector_node");

        ros::NodeHandle nh("~");
        ImageConverter ic(nh);
        
        ros::spin();
        return 0;
    }
