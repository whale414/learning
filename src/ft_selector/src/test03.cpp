#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include "ft_detector/all.h"
#include"ft_detector/armor.h"
#include "ros/ros.h"

#include "ft_tracker/track.h"

#include<iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include"image_transport/image_transport.h"
#include<yaml-cpp/yaml.h>

#include"cv_bridge/cv_bridge.h"

#include <sensor_msgs/CameraInfo.h>
#include <Eigen/Dense>
#include <opencv2/core/eigen.hpp>

#include<ros/package.h>

#include"ft_selector/selectorConfig.h"
#include<dynamic_reconfigure/server.h>

#include <tf2_ros/transform_broadcaster.h>


struct LetterboxInfo {
    float scale;
    float pad_x;
    float pad_y;
    int orig_w;
    int orig_h;
    int new_w;
    int new_h;
};

struct ArmorDetection {
    int color_id;    
    int number_id;  
    float color_score;
    float number_score;
    std::array<cv::Point2f, 4> corners_model; 
    std::array<cv::Point2f, 4> corners_model_order; 
    std::array<cv::Point2f, 4> corners_pnp;
};

static constexpr int kInW = 640;
static constexpr int kInH = 480;
static constexpr int kInC = 3;
static constexpr int kNumChannels = 21;
static constexpr int kNumCandidates = 6300;
static constexpr float kPadValue = 124.f;
static constexpr size_t kInputSize = static_cast<size_t>(kInC) * kInH * kInW;
static constexpr size_t kOutputSize = static_cast<size_t>(kNumChannels) * kNumCandidates;



 float color_thresh ;
 float number_thresh ;
 float all_cs_thresh ;


class Selecter{
private:

ros::NodeHandle nh_;
image_transport::ImageTransport it_;

std::mutex info_mutex_;

// 初始化 ORT
    Ort::Env env;
    Ort::Session session;
    Ort::MemoryInfo mem_info;
  
    double Light_WIDTH_small;
    double Light_WIDTH_large;
    double Light_Height_small;
    double Light_Height_large;

    cv::Mat K, D;
    bool camera_info = false;

 ros::Subscriber info_sub;
 std::string info_topic;

 image_transport::Publisher ft_pub;
 std::string ft_P_topic;

 image_transport::Subscriber ft_sub;
 std::string ft_S_topic;

 ros::Publisher ft_ros_pub;
 std::string ft_ros_topic;

 ros::Subscriber ft_tracker_sub;
 std::string ft_tracker_topic;

 dynamic_reconfigure::Server<ft_selector::selectorConfig>* server_;

ros::Time main_stamp_now;//当前时间 
ros::Time main_stamp_last;//上一次时间

double dis_first_last; 
bool first = true;
int index;


LetterboxInfo preprocess(const cv::Mat& img, std::vector<float>& input_blob);
std::vector<float> runInference(Ort::Session& session, Ort::MemoryInfo& mem_info,const std::vector<float>& input_blob) ;
std::vector<ArmorDetection> decode(const std::vector<float>& out,const LetterboxInfo& lb,const cv::Size& orig_size);
cv::Rect2f boundingRect(const std::array<cv::Point2f, 4>& pts);
float iou(const cv::Rect2f& a, const cv::Rect2f& b);
std::vector<ArmorDetection> all(std::vector<ArmorDetection> dets);
void mainCallback(const sensor_msgs::ImageConstPtr& msg);
//void mainCallback();
void CameraCallback(const sensor_msgs::CameraInfo& msg);
void dyCallback(ft_selector::selectorConfig &dyconfig,uint32_t level);
void poseCallback (const Eigen::Quaterniond& q , const cv::Mat& tvec ,ros::Time stamp,int index);
void IDCallback (const ft_tracker::track::ConstPtr& msg);




public:
    Selecter(ros::NodeHandle& nh): nh_("~"),it_(nh_),

    // 初始化 ORT
    env(ORT_LOGGING_LEVEL_WARNING, "ArmorDet"),
    session(nullptr),
    mem_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
    {

          //读
        std::string file_path = ros::package::getPath("ft_detector") + "/config/yaml.yaml";
    
        YAML::Node config = YAML::LoadFile(file_path);
        YAML::Node det = config["ft_selector_node"];

    color_thresh = det["color_thresh"].as<double>();
    number_thresh = det["number_thresh"].as<double>();
    all_cs_thresh = det["all_cs_thresh"].as<double>();


    
    Light_WIDTH_small = det["Light_WIDTH_small"].as<double>();
    Light_WIDTH_large = det["Light_WIDTH_large"].as<double>();
    Light_Height_small = det["Light_Height_small"].as<double>();
    Light_Height_large = det["Light_Height_large"].as<double>();
        
     nh_.param<std::string>("ft_S_sub",ft_S_topic,"/hk_camera/image_raw");
     nh_.param<std::string>("ft_P_pub",ft_P_topic,"/ft/detection_test");
     nh_.param<std::string>("ft_ros_pub",ft_ros_topic,"/ft/detection");
     nh_.param<std::string>("info_topic", info_topic, "/hk_camera/camera_info");
     nh_.param<std::string>("ft_tracker_sub",ft_tracker_topic,"/ft/track");

    server_ = new dynamic_reconfigure::Server<ft_selector::selectorConfig>(nh_);

        //绑定回调
    dynamic_reconfigure::Server<ft_selector::selectorConfig>::CallbackType f;

        //用boost：：bind把自定义dynamic函数绑定上去
    f = boost::bind(&Selecter::dyCallback,this,_1,_2);
    server_ ->setCallback(f);//设置给服务器，调用指定的值

    Ort::SessionOptions opts;
    session = Ort::Session(env,"/root/vision/learning/src/ft_selector/model/armor.onnx",opts);

     ft_sub = it_.subscribe(ft_S_topic,1,&Selecter::mainCallback,this,image_transport::TransportHints("compressed"));
     ft_pub = it_.advertise(ft_P_topic,1);
     info_sub = nh_.subscribe(info_topic, 1, &Selecter::CameraCallback, this);
     ft_tracker_sub = nh_.subscribe(ft_P_topic,1,&Selecter::IDCallback,this);
     ft_ros_pub = nh_.advertise<ft_detector::all>(ft_ros_topic,1);

    }


    //void run(){
      //  mainCallback();}

};


void Selecter::IDCallback (const ft_tracker::track::ConstPtr& msg){
    index = msg->id;
}




void Selecter::dyCallback(ft_selector::selectorConfig &dyconfig,uint32_t level){
 //   #color_thresh: 0.5  ,  number_thresh: 0.25  ,  all_cs_thresh: 0.45
    color_thresh = dyconfig.color_thresh;
    number_thresh = dyconfig.number_thresh;
    all_cs_thresh = dyconfig.all_cs_thresh;
}



//tf
void Selecter::poseCallback (const Eigen::Quaterniond& q , const cv::Mat& tvec ,ros::Time stamp,int index){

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



//相机
void Selecter::CameraCallback(const sensor_msgs::CameraInfo& msg)
{
    std::lock_guard<std::mutex> lock(info_mutex_);
    K = cv::Mat(3, 3, CV_64F, (void*)msg.K.data()).clone();
    D = cv::Mat(msg.D.size(), 1, CV_64F, (void*)msg.D.data()).clone();
    camera_info = true;
}



//预处理
LetterboxInfo Selecter::preprocess(const cv::Mat& img, std::vector<float>& input_blob) {
    LetterboxInfo lb{};
    //原图
    lb.orig_w = img.cols;
    lb.orig_h = img.rows;

    //选最小防止被剪掉
    //static_cast<float> 防止整数除法截断
    lb.scale = std::min(static_cast<float>(kInW) / img.cols,static_cast<float>(kInH) / img.rows);
    lb.new_w = static_cast<int>(std::round(img.cols * lb.scale));
    lb.new_h = static_cast<int>(std::round(img.rows * lb.scale));
    //防止浮点数取整误差
    lb.new_w = std::min(lb.new_w, kInW);
    lb.new_h = std::min(lb.new_h, kInH);

    const int left = (kInW - lb.new_w) / 2;
    const int top  = (kInH - lb.new_h) / 2;
    lb.pad_x = static_cast<float>(left);
    lb.pad_y = static_cast<float>(top);

    //等比缩放，0表示不使用比例缩放
    //居中补边
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);

    cv::Mat canvas(kInH, kInW, CV_8UC3,cv::Scalar(kPadValue, kPadValue, kPadValue));
    resized.copyTo(canvas(cv::Rect(left, top, lb.new_w, lb.new_h)));

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    //CHW模型输入
    input_blob.resize(kInputSize);
    const int plane = kInH * kInW;
    std::vector<cv::Mat> chw(kInC);
    for (int c = 0; c < kInC; ++c) {
        chw[c] = cv::Mat(kInH, kInW, CV_32F,
                         input_blob.data() + static_cast<size_t>(c) * plane);
    }
    cv::split(rgb, chw);
    return lb;
}



// 推理 
std::vector<float> Selecter::runInference(Ort::Session& session, Ort::MemoryInfo& mem_info,const std::vector<float>& input_blob) {
//输入
    std::array<int64_t, 4> input_shape{1, kInC, kInH, kInW};

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info,
        const_cast<float*>(input_blob.data()), 
        input_blob.size(),
        input_shape.data(),
        input_shape.size());

    const char* input_names[]  = {"images"};
    const char* output_names[] = {"output0"};

    std::vector<Ort::Value> outputs = session.Run(Ort::RunOptions{nullptr},
        input_names, &input_tensor, 1,output_names, 1);

    float* out = outputs[0].GetTensorMutableData<float>();
    auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();

    // std::string s;
    // for(auto d: shape) s += std::to_string(d) + " ";
    // ROS_INFO("output shape: %s", s.c_str());

    // int nonzero = 0;
    // for (size_t k = 0; k < kOutputSize; ++k) if (out[k] != 0.f) nonzero++;
    // ROS_INFO("nonzero elements: %d / %zu", nonzero, kOutputSize);

    return std::vector<float>(out, out + kOutputSize);
}




//解码
std::vector<ArmorDetection> Selecter::decode(const std::vector<float>& out,const LetterboxInfo& lb,const cv::Size& orig_size) {

    std::vector<ArmorDetection> dets;
    //预先分配
    dets.reserve(64);

    const float* p = out.data();
    constexpr int N = kNumCandidates;

    for (int i = 0; i < N; i++) {
        int best_color = -1;
        float max_1 = 0.f;
        for (int c = 0; c < 3; c++) {
            float s = p[static_cast<size_t>(c) * N + i];
            if (s > max_1) {
                max_1 = s; 
                best_color = c;
            }
        }
  
        if (max_1 < color_thresh) continue;

        // 编号 4..12
        int best_num = -1;
        float max_2 = 0.f;
        for (int c = 0; c < 9; c++) {
            float s = p[static_cast<size_t>(4 + c) * N + i];
            if (s > max_2) { 
                max_2 = s; 
                best_num = c; 
            }
        }

        
        float raw_c = p[static_cast<size_t>(best_color) * N + i];   
        float raw_n = p[static_cast<size_t>(4 + best_num) * N + i];     

        if (raw_c > 0.05f || raw_n > 0.05f) {
        ROS_INFO("i=%d color(ch%d)=%.4f num(ch%d)=%.4f prod=%.4f ",
            i, best_color, raw_c, 4 + best_num, raw_n,
            raw_c * raw_n);

        }


      
//判断是都合适
        if (max_2 < number_thresh) continue;

        ArmorDetection d;
        d.color_id = best_color;
        d.number_id = best_num;
        d.color_score = max_1;
        d.number_score = max_2;


        for (int k = 0; k < 4; k++) {
            float x_model = p[static_cast<size_t>(13 + 2 * k) * N + i];
            float y_model = p[static_cast<size_t>(14 + 2 * k) * N + i];
            d.corners_model[k] = {x_model, y_model};
        }



//把模型打回去
auto to_orig = [&](const cv::Point2f& pt) {
            float x = (pt.x - lb.pad_x) / lb.scale;
            float y = (pt.y - lb.pad_y) / lb.scale;
            //越界
            x = std::max(0.f,std::min(x,static_cast<float>(orig_size.width - 1)));
            y = std::max(0.f,std::min(y,static_cast<float>(orig_size.height -1 )));
            return cv::Point2f(x, y);
        };

        const cv::Point2f LT = to_orig(d.corners_model[0]);
        const cv::Point2f LB = to_orig(d.corners_model[1]);
        const cv::Point2f RB = to_orig(d.corners_model[2]);
        const cv::Point2f RT = to_orig(d.corners_model[3]);

        d.corners_model_order = {LT, LB, RB, RT};
        d.corners_pnp = {LT, RT, RB, LB};

        dets.push_back(d);
    }
    return dets;
}




// NMS，筛好框
cv::Rect2f Selecter::boundingRect(const std::array<cv::Point2f, 4>& pts) {

    float min_x = pts[0].x;
    float max_x = pts[0].x;
    float min_y = pts[0].y; 
    float max_y = pts[0].y;

    for (int i = 1; i < 4; i++) {
        min_x = std::min(min_x, pts[i].x);
        max_x = std::max(max_x, pts[i].x);
        min_y = std::min(min_y, pts[i].y);
        max_y = std::max(max_y, pts[i].y);
    }

    //rect(TL：x,y,width,height)
    return cv::Rect2f(min_x, min_y, max_x - min_x, max_y - min_y);
}


//交并比例，把重叠的扔了
float Selecter::iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();//交
    const float uni = a.area() + b.area() - inter;//全
    //1：完全，0：不
    if( inter >0)
        return inter/uni;
    else
        return 0.f;
}



std::vector<ArmorDetection> Selecter::all(std::vector<ArmorDetection> dets) {

    std::vector<cv::Rect2f> boxes(dets.size());
    std::vector<float> scores(dets.size());

    for (size_t i = 0; i < dets.size(); i++) {
        boxes[i]  = boundingRect(dets[i].corners_pnp);
        scores[i] = dets[i].color_score * dets[i].number_score;
    }

    std::vector<int> num(dets.size());
    for (size_t i = 0; i < num.size(); i++) 
        num[i] = static_cast<int>(i);
        
    //降序取得max
    std::sort(num.begin(), num.end(),[&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<char> removed(dets.size(), 0);//初始化一个全部有效
    std::vector<ArmorDetection> kept;

    for (size_t simple = 0; simple < num.size(); simple++) {
        const int a = num[simple];
        if (removed[a]) 
        continue;

        kept.push_back(dets[a]);

        for (size_t j = simple + 1; j < num.size(); j++) {
            const int b = num[j];

            if (removed[b])
            continue;

            if (iou(boxes[a], boxes[b]) > all_cs_thresh) 
                removed[b] = 1;
        }
    }
    return kept;
}




void Selecter::mainCallback(const sensor_msgs::ImageConstPtr& msg){
//void Selecter::mainCallback(){

    int index;
    //读时间：
    main_stamp_now = msg->header.stamp;

    if(first){
        first = false;
        main_stamp_last = main_stamp_now;
    }

    dis_first_last = std::abs((main_stamp_now - main_stamp_last).toSec());
    ROS_INFO("两者时间差距为： %f",dis_first_last);

     cv_bridge::CvImageConstPtr cv_ptr;
     try{
         cv_ptr = cv_bridge::toCvShare(msg,sensor_msgs::image_encodings::BGR8);  
     }
     catch(cv_bridge::Exception& e){
         ROS_ERROR("cv_bridge exception:%s",e.what());
         return;
     }

    // // 读图
     cv::Mat img;
     img = cv_ptr -> image.clone();


    //cv::Mat img = cv::imread("/root/vision/learning/src/ft_selector/image/sample_2.jpg");

    if (img.empty()) { 
        ROS_ERROR("imread failed"); return; 
    }

    // 预处理
    std::vector<float> input_blob;
    LetterboxInfo lb = preprocess(img, input_blob);

    // 推理
    std::vector<float> out = runInference(session, mem_info ,input_blob);

    // 解码
    std::vector<ArmorDetection> dets = decode(out, lb, img.size());

    // NMS去重
    dets = all(std::move(dets));


    // for(int i = 0;i< dets.size();i++){
    // ArmorDetection ooot ;
    // ooot.color_id = dets[i].color_id;
    // ooot.number_id = dets[i].number_id;
    // for(int j = 0;j<4;j++){
    //     ooot.corners_model [j]= dets[i].corners_model[j];
    // }
   // }


    // 画框
    for(size_t num1 = 0;num1< dets.size(); num1++){
        for(int i = 0;i<4;i++){
            cv::Point2f p1 = dets[num1].corners_pnp[i];
            cv::Point2f p2 = dets[num1].corners_pnp[(i+1)%4];
            cv::line(img ,p1,p2,cv::Scalar(0,255,0),2);
        }
    
        cv::putText(img,
                    std::to_string(dets[num1].color_id) + "-" + std::to_string(dets[num1].number_id),
                    dets[num1].corners_pnp[0], cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);

        
    }
     cv_bridge::CvImage out_img;
     out_img.header = msg->header;
     out_img.encoding = sensor_msgs::image_encodings::BGR8;
     out_img.image = img.clone();
     ft_pub.publish(out_img.toImageMsg());
    // cv::imwrite("/root/vision/learning/src/ft_selector/image/result.jpg",img);

    cv::Mat local_K,local_D;
    bool local_armor_info =false;
    {
        std::lock_guard<std::mutex> lock(info_mutex_);
        local_D = D.clone();
        local_K = K.clone();
        local_armor_info = camera_info;
    }

    ft_detector::all all_msg;
    all_msg.header = msg->header;
    all_msg.header.frame_id = "camera_optical_frame";

    for(size_t i =0; i<dets.size();i++){
        ft_detector::armor single_msg;
        single_msg.id = "armor " + std::to_string(i);
        bool red_R =false;
        if (dets[i].color_id ==0)
        red_R = true;
        single_msg.is_red = red_R;

            std::vector<cv::Point2d> img_points{
                {dets[i].corners_pnp[0].x,dets[i].corners_pnp[0].y },
                {dets[i].corners_pnp[1].x,dets[i].corners_pnp[1].y },
                {dets[i].corners_pnp[2].x,dets[i].corners_pnp[2].y },
                {dets[i].corners_pnp[3].x,dets[i].corners_pnp[3].y },
           
        };


        //判断大小
        // 上边宽、下边宽、左边高、右边高
        double w_top = cv::norm(cv::Point2f(dets[i].corners_pnp[1] - dets[i].corners_pnp[0]));
        double w_bot = cv::norm(cv::Point2f(dets[i].corners_pnp[2] - dets[i].corners_pnp[3]));
        double h_left = cv::norm(cv::Point2f(dets[i].corners_pnp[3] - dets[i].corners_pnp[0]));
        double h_right = cv::norm(cv::Point2f(dets[i].corners_pnp[2] - dets[i].corners_pnp[1]));

        double w_px = (w_top + w_bot) / 2.0;
        double h_px = (h_left + h_right) / 2.0;
        double ratio_px = w_px / h_px;

        std::vector <cv::Point3d> object_points;

        if(ratio_px >3.5){
            single_msg.is_large_armor = true;
        object_points = {//板子四个点
            {-Light_WIDTH_large/2,-Light_Height_large/2,0},
            {Light_WIDTH_large/2,-Light_Height_large/2,0},
            {Light_WIDTH_large/2,Light_Height_large/2,0},
            {-Light_WIDTH_large/2,Light_Height_large/2,0}
            };
        }
        else {
            single_msg.is_large_armor = false;
            object_points = {//板子四个点
            {-Light_WIDTH_large/2,-Light_Height_large/2,0},
            {Light_WIDTH_large/2,-Light_Height_large/2,0},
            {Light_WIDTH_large/2,Light_Height_large/2,0},
            {-Light_WIDTH_large/2,Light_Height_large/2,0}
            };
        }
        cv::Mat tvec,rvec;
        bool pnp = false;
        

        if(local_armor_info){
        pnp = cv::solvePnP(object_points,img_points,local_K,local_D,rvec,tvec,false,cv::SOLVEPNP_IPPE);
        }

        if (pnp && !rvec.empty() && !tvec.empty() && tvec.total() == 3) {
            cv::Mat R;
            cv::Rodrigues(rvec, R);
            if (cv::countNonZero(R != R) == 0) {
                Eigen::Matrix3d m;
                cv::cv2eigen(R, m);
                Eigen::Quaterniond q(m);
                q.normalize();

                single_msg.Pose.position.x = tvec.at<double>(0);
                single_msg.Pose.position.y = tvec.at<double>(1);
                single_msg.Pose.position.z = tvec.at<double>(2);

                single_msg.Pose.orientation.x = q.x();
                single_msg.Pose.orientation.y = q.y();
                single_msg.Pose.orientation.z = q.z();
                single_msg.Pose.orientation.w = q.w();

                Selecter::poseCallback (q , tvec ,main_stamp_now ,index);
            }

        }
        all_msg.armors.push_back(single_msg);
  
    }
    ft_ros_pub.publish(all_msg);

    main_stamp_last = main_stamp_now;


}





int main(int argc, char** argv){
    setlocale(LC_CTYPE, "zh_CN.utf8");
    ros::init(argc, argv, "ft_selector_node");

    ros::NodeHandle nh("~");
    Selecter ic(nh);

    //ic.run();
    ros::spin();
    return 0;
}