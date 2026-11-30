#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include "ft_detector/all.h"
#include"ft_detector/armor.h"
#include "ros/ros.h"

#include<iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include"image_transport/image_transport.h"


#include "ft_selector/selector.h"
#include "ft_selector/x_y.h"

#include"cv_bridge/cv_bridge.h"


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

const float color_thresh = 0.5f;//yaml
const float number_thresh = 0.25f;
const float all_cs_thresh = 0.45f;


class Selector{
private:

ros::NodeHandle nh_;
image_transport::ImageTransport it_;

// 初始化 ORT
    Ort::Env env;
    Ort::Session session;
    Ort::MemoryInfo mem_info;
  


 //image_transport::Publisher ft_pub;
 //std::string ft_P_topic;

 image_transport::Subscriber ft_sub;
 std::string ft_S_topic;

 ros::Publisher ft_O_pub;
 std::string ft_O_topic;


LetterboxInfo preprocess(const cv::Mat& img, std::vector<float>& input_blob);
std::vector<float> runInference(Ort::Session& session, Ort::MemoryInfo& mem_info,const std::vector<float>& input_blob) ;
std::vector<ArmorDetection> decode(const std::vector<float>& out,const LetterboxInfo& lb,const cv::Size& orig_size);
cv::Rect2f boundingRect(const std::array<cv::Point2f, 4>& pts);
float iou(const cv::Rect2f& a, const cv::Rect2f& b);
std::vector<ArmorDetection> all(std::vector<ArmorDetection> dets);
void mainCallback(const sensor_msgs::ImageConstPtr& msg);
//void mainCallback();


public:
    Selector(ros::NodeHandle& nh): nh_("~"),it_(nh_),

    // 初始化 ORT
    env(ORT_LOGGING_LEVEL_WARNING, "ArmorDet"),
    session(nullptr),
    mem_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
    {
        
     nh_.param<std::string>("ft_S_topic",ft_S_topic,"/hk_camera/image_raw");
     //nh_.param<std::string>("ft_P_pub",ft_P_topic,"/ft/detection_test");
     nh_.param<std::string>("ft_O_topic",ft_O_topic,"/ft/select");

    Ort::SessionOptions opts;
    session = Ort::Session(env,"/root/vision/learning/src/ft_selector/model/armor.onnx",opts);

     ft_sub = it_.subscribe(ft_S_topic,1,&Selector::mainCallback,this,image_transport::TransportHints("compressed"));
     ft_O_pub = nh_.advertise<ft_selector::selector>(ft_O_topic,1);
     //ft_pub = it_.advertise(ft_P_topic,1);
    }


    //void run(){
      //  mainCallback();}

};



//预处理
LetterboxInfo Selector::preprocess(const cv::Mat& img, std::vector<float>& input_blob) {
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
    for (int c = 0; c < kInC; c++) {
        chw[c] = cv::Mat(kInH, kInW, CV_32F,
        input_blob.data() + static_cast<size_t>(c) * plane);
    }
    cv::split(rgb, chw);
    return lb;
}



// 推理 
std::vector<float> Selector::runInference(Ort::Session& session, Ort::MemoryInfo& mem_info,const std::vector<float>& input_blob) {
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

    return std::vector<float>(out, out + kOutputSize);
}




//解码
std::vector<ArmorDetection> Selector::decode(const std::vector<float>& out,const LetterboxInfo& lb,const cv::Size& orig_size) {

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
cv::Rect2f Selector::boundingRect(const std::array<cv::Point2f, 4>& pts) {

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
float Selector::iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();//交
    const float uni = a.area() + b.area() - inter;//全
    //1：完全，0：不
    if( inter >0)
        return inter/uni;
    else
        return 0.f;
}



std::vector<ArmorDetection> Selector::all(std::vector<ArmorDetection> dets) {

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



void Selector::mainCallback(const sensor_msgs::ImageConstPtr& msg){
//void Selecter::mainCallback(){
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

    //发消息
    ft_selector::selector sum_msg;
   
    sum_msg.header.stamp = msg -> header.stamp;

    for(int i =0;i<dets.size();i++){
      
        ft_selector::x_y TL;
        ft_selector::x_y TR;
        ft_selector::x_y BR;
        ft_selector::x_y BL;

        TL.x = dets[i].corners_pnp[0].x;
        TL.y = dets[i].corners_pnp[0].y;
        sum_msg.TL.push_back(TL);

        TR.x = dets[i].corners_pnp[1].x;
        TR.y = dets[i].corners_pnp[1].y;
        sum_msg.TR.push_back(TR);

        BR.x = dets[i].corners_pnp[2].x;
        BR.y = dets[i].corners_pnp[2].y;
        sum_msg.BR.push_back(BR);

        BL.x = dets[i].corners_pnp[3].x;
        BL.y = dets[i].corners_pnp[3].y;
        sum_msg.BL.push_back(BL);
    }
    ft_O_pub.publish(sum_msg);
    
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
    //  cv_bridge::CvImage out_img;
    //  out_img.header = msg->header;
    //  out_img.encoding = sensor_msgs::image_encodings::BGR8;
    //  out_img.image = img.clone();
    //  ft_pub.publish(out_img.toImageMsg());
    // cv::imwrite("/root/vision/learning/src/ft_selector/image/result.jpg",img);
  
}



int main(int argc, char** argv){
    setlocale(LC_CTYPE, "zh_CN.utf8");
    ros::init(argc, argv, "ft_selector_node");

    ros::NodeHandle nh("~");
    Selector ic(nh);

    //ic.run();
    ros::spin();
    return 0;
}