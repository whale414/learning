#ifndef FT_TRACKER_TEST04
#define FT_TRACKER_TEST04    
  
#include<iostream>
#include<opencv2/opencv.hpp>
#include"ros/ros.h"
#include "ft_detector/all.h"
#include "ft_detector/armor.h"
#include "ft_tracker/track.h"
#include<cmath>
#include<vector>


#include <visualization_msgs/Marker.h>
#include "ft_tracker/target.h"

#include <visualization_msgs/Marker.h>

class ekf_test02{
private:
ros::NodeHandle nh_;
    double w = 0;

    cv::Mat x_;//状态向量
    cv::Mat P_;
    cv::Mat F_;//状态转移雅可比
    cv::Mat H_;//观测雅可比
    cv::Mat Q_;      
    cv::Mat R_;       
    cv::Mat I8_;
    
    double Q_2 = 0.01;//
    double R_2 = 0.1;//
    double P_2 = 1.0;//

    double r = 0.15;
    double T = 0.1;
    double gate = 0.5;//

    double lost_time = 0.5;
    size_t MAX_TRAIL = 800;

    double last_time = 0.0;
    double now_time = 0.0;
    double last_useful_time;
    double dt = 0.0;

    bool first = true;
    bool has_target = false;
    bool tracking = false;
    bool valid = false;

    int id;
    int state_size = 8;//[x,y,z,vx,vy,vz]
    int measurement_size = 3;
    int control_size = 0;

    ros::Publisher target_pub;
    std::string target_topic;

    ros::Publisher marker_pub;
    std::string marker_topic;

    std::vector<geometry_msgs::Point> measurements;
    std::vector<geometry_msgs::Point> predictions;

    ros::Subscriber sub;
    std::string topic;

    double theta_pred;
    double theta;

    cv::Point3f see;
    cv::Point3f center;
    cv::Point3f center_pred;
    cv::Point3f last_pose_real_ekf;
    cv::Point3f last_pose_predict_ekf;
    cv::Point3f vc_;

public:
ekf_test02(ros::NodeHandle& nh): nh_(nh)
{
    nh_.param<std::string>("target_pub",target_topic,"/ft/target");
    target_pub = nh_.advertise<ft_tracker::target>(target_topic,1);

    nh_.param<std::string>("marker_pub",marker_topic,"/ft/target/marker");
    marker_pub = nh_.advertise<visualization_msgs::Marker>("/ft/target/marker", 1);

    nh_.param<std::string>("topic",topic,"/ft/detection");
    sub = nh_.subscribe<ft_detector::all>("/ft/detection",1,&ekf_test02::msgcallback,this);
}

static double dist3(const cv::Point3f& a,const cv::Point3f& b)//两点距离
    {
        double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    }

void configureKalman();

double normalizeAngle(double a);

void initEKF(const cv::Point3f& p);

bool option_same_armor(const ft_detector::all::ConstPtr& msg, cv::Point3f& p);

void predicting (double dt);

void H_EKF(double theta);

void correcting(const cv::Point3f& p,double dt);

void stop();
void life();

void update();
void publishTarget(const std_msgs::Header& header);
void publishMarker(const std_msgs::Header& header);

void msgcallback(const ft_detector::all::ConstPtr& msg);

};

#endif