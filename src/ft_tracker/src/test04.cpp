#include"ros/ros.h"
#include"test04.h"
#include<opencv2/opencv.hpp>
#include"cmath"
#include<vector>
#include <visualization_msgs/Marker.h>

    // int state_size = 8;//[x,y,z,vx,vy,vz]
    // int measurement_size = 3;
    // int control_size = 0;

void ekf_test02::configureKalman(){
    x_ = cv::Mat::zeros(8,1,CV_32F);
    P_ = cv::Mat::eye(8,8,CV_32F) * P_2;
    P_.at<float>(6,6) = 0.5;
    P_.at<float>(7,7) = 1.0;

    Q_ = cv::Mat::eye(8,8,CV_32F) * Q_2;
    Q_.at<float>(6,6) = Q_2;
    
    R_ = cv::Mat::eye(3,3,CV_32F) * R_2;
    I8_ = cv::Mat::eye(8,8,CV_32F);
    F_ = cv::Mat::eye(8,8,CV_32F);
    H_ = cv::Mat::zeros(3,8,CV_32F);
}


double ekf_test02::normalizeAngle(double a) {
    while (a >  M_PI) a -= 2 * M_PI;
    while (a < -M_PI) a += 2 * M_PI;
    return a;
}



void ekf_test02::initEKF(const cv::Point3f& p){
    configureKalman();
    //ROS_INFO("111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111");

    this -> theta =0.0;
    theta = normalizeAngle(theta);
    this -> w = 0.0;
    this-> center = p;

    x_.at<float>(0) = center.x;
    x_.at<float>(1) = center.y;
    x_.at<float>(2) = center.z;
    x_.at<float>(3) = 0.0;
    x_.at<float>(4) = 0.0;
    x_.at<float>(5) = 0.0;
    x_.at<float>(6) = theta;
    x_.at<float>(7) = 0.0;

    first = false;
    }



bool ekf_test02::option_same_armor(const ft_detector::all::ConstPtr& msg, cv::Point3f& see){
    bool has_measurement = !msg->armors.empty();
    if(!has_measurement)
    return false;

    int best = 0;
    double best_distance = 10000;
    if(has_target){
        cv::Point3f p_pred{
        static_cast<float>( center_pred.x - r*std::cos(theta_pred)),
        static_cast<float>(center_pred.y - r*std::sin(theta_pred)),
        static_cast<float>(center_pred.z)
    };

        for(size_t i = 0 ; i<msg->armors.size();i++){
            cv::Point3f p_now = {static_cast<float> (msg->armors[i].Pose.position.x) , 
                                static_cast<float>(msg->armors[i].Pose.position.y),
                                static_cast<float>(msg->armors[i].Pose.position.z)};
            double distance = ekf_test02::dist3(p_pred,p_now);
            if(distance <best_distance){
                best_distance = distance;
                best = i;
            }
        }
    }

    see.x = msg->armors[best].Pose.position.x;
    see.y = msg->armors[best].Pose.position.y;
    see.z = msg->armors[best].Pose.position.z;

    return true;
}




void ekf_test02::predicting (double dt){
     //ROS_INFO("222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222");
    if(dt <=0.0 ){
        center_pred = center;
        theta_pred = theta; 
        return;
    }

    x_.at<float>(0) += x_.at<float>(3) * dt;
    x_.at<float>(1) += x_.at<float>(4) * dt;
    x_.at<float>(2) += x_.at<float>(5) * dt;
    x_.at<float>(6) = normalizeAngle(x_.at<float>(6) + x_.at<float>(7) * dt );

    F_ = cv::Mat::eye(8,8,CV_32F);
    F_.at<float>(0,3) = dt;
    F_.at<float>(1,4) = dt;
    F_.at<float>(2,5) = dt;
    F_.at<float>(6,7) = dt;

    P_ = F_*P_*F_.t() + Q_;

    center_pred.x = x_.at<float>(0);
    center_pred.y = x_.at<float>(1);
    center_pred.z = x_.at<float>(2);
    theta_pred = x_.at<float>(6);

}



void ekf_test02::H_EKF(double theta_pred){

    H_ = cv::Mat::zeros(3,8,CV_32F);
    H_.at<float>(0,0) = 1.0;
    H_.at<float>(1,1) = 1.0;
    H_.at<float>(2,2) = 1.0;
    //导
    H_.at<float>(0,6) = r* std::sin(theta_pred);
    H_.at<float>(1,6) = -r* std::cos(theta_pred);

}


//新息
void ekf_test02::correcting(const cv::Point3f& p,double dt){
    //ROS_INFO("3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333");
    cv::Point3f p_pred ;

    p_pred.x = center_pred.x - r*std::cos(theta);
    p_pred.y = center_pred.y - r*std::sin(theta);
    p_pred.z = center_pred.z;


    cv::Mat y = (cv::Mat_<float>(3,1)<<p.x - p_pred.x,  p.y - p_pred.y ,  p.z - p_pred.z);

    ekf_test02::H_EKF(theta);

    //新息
    cv::Mat S = H_*P_ * H_.t() + R_;

    //协方差
    cv::Mat K = P_*H_.t() * S.inv();

    x_ = x_ + K*y;

    x_.at<float>(6) = normalizeAngle(x_.at<float>(6));

    P_ = (I8_ - K*H_)*P_;

    center.x = x_.at<float>(0);
    center.y = x_.at<float>(1);
    center.z = x_.at<float>(2);
    vc_.x = x_.at<float>(3);
    vc_.y = x_.at<float>(4);
    vc_.z = x_.at<float>(5);
    theta = x_.at<float>(6);
    w = x_.at<float>(7);

    center_pred = center;
    theta_pred = theta;

}



void ekf_test02::update(){
    last_pose_real_ekf.x = center.x - r * std::cos(theta);
    last_pose_real_ekf.y = center.y - r * std::sin(theta);
    last_pose_real_ekf.z = center.z;

    double dt_theta = normalizeAngle(theta + w*T);
    cv::Point3f center_T = center + vc_ * T;
    last_pose_predict_ekf.x = center_T.x - r*std::cos(dt_theta);
    last_pose_predict_ekf.y = center_T.y - r*std::sin(dt_theta);
    last_pose_predict_ekf.z = center_T.z;

}






void ekf_test02::publishTarget(const std_msgs::Header& header) {
    ft_tracker::target t;
// std_msgs/Header header

// bool valid
// int32 target_id

// geometry_msgs/Point position
// geometry_msgs/Point position_predict
    t.header = header;
    t.valid = valid;
    t.target_id = id;
    t.position.x = last_pose_real_ekf.x;
    t.position.y = last_pose_real_ekf.y;
    t.position.z = last_pose_real_ekf.z;
    t.position_predict.x = last_pose_predict_ekf.x;
    t.position_predict.y = last_pose_predict_ekf.y;
    t.position_predict.z = last_pose_predict_ekf.z;
 
    target_pub.publish(t);

    publishMarker(header);
}


void ekf_test02::publishMarker(const std_msgs::Header& header){

    //车心//blue
    visualization_msgs::Marker center_marker;
    center_marker.header.stamp = header.stamp;
    center_marker.header.frame_id = header.frame_id;
    center_marker.ns = "predict_point";
    center_marker.id = 24;
    center_marker.type = visualization_msgs::Marker::SPHERE;
    center_marker.action = visualization_msgs::Marker::ADD;
    center_marker.pose.position.x = center.x;
    center_marker.pose.position.y = center.y;
    center_marker.pose.position.z = center.z;
    center_marker.pose.orientation.w = 1.0;
    center_marker.scale.x = 0.08;
    center_marker.scale.y = 0.08;
    center_marker.scale.z = 0.08;

    center_marker.color.r = 0.0;
    center_marker.color.g = 0.0;
    center_marker.color.b = 1.0;
    
    center_marker.color.a = 1.0;
    marker_pub.publish(center_marker);


    //板//red
    visualization_msgs::Marker armor_now;
    armor_now.header.stamp = header.stamp;
    armor_now.header.frame_id = header.frame_id;
    armor_now.ns = "armor_now";
    armor_now.id = 23;
    armor_now.type = visualization_msgs::Marker::SPHERE;
    armor_now.action = visualization_msgs::Marker::ADD;
    armor_now.pose.position.x = last_pose_real_ekf.x;
    armor_now.pose.position.y = last_pose_real_ekf.y;
    armor_now.pose.position.z = last_pose_real_ekf.z;
    armor_now.pose.orientation.w = 1.0;
    armor_now.scale.x = 0.05;
    armor_now.scale.y = 0.05;
    armor_now.scale.z = 0.05;

    armor_now.color.r = 1.0;
    armor_now.color.g = 0.0;
    armor_now.color.b = 0.0;
    
    armor_now.color.a = 0.5;
    marker_pub.publish(armor_now);

    //预测//g
    visualization_msgs::Marker armor_predict;
    armor_predict.header.stamp = header.stamp;
    armor_predict.header.frame_id = header.frame_id;
    armor_predict.ns = "armor_predict";
    armor_predict.id = 40;
    armor_predict.type = visualization_msgs::Marker::SPHERE;
    armor_predict.action = visualization_msgs::Marker::ADD;
    armor_predict.pose.position.x = last_pose_predict_ekf.x;
    armor_predict.pose.position.y = last_pose_predict_ekf.y;
    armor_predict.pose.position.z = last_pose_predict_ekf.z;
    armor_predict.pose.orientation.w = 1.0;
    armor_predict.scale.x = 0.05;
    armor_predict.scale.y = 0.05;
    armor_predict.scale.z = 0.05;
    armor_predict.color.r = 0.0;
    armor_predict.color.g = 1.0;
    armor_predict.color.b = 0.0;

    armor_predict.color.a = 1.0;

    marker_pub.publish(armor_predict);

    geometry_msgs::Point b;
    b.x = last_pose_predict_ekf.x;
    b.y = last_pose_predict_ekf.y; 
    b.z = last_pose_predict_ekf.z;
    predictions.push_back(b);
    if(predictions.size() > MAX_TRAIL) predictions.erase(predictions.begin());

    geometry_msgs::Point m;
    m.x = last_pose_real_ekf.x;
    m.y = last_pose_real_ekf.y;
    m.z = last_pose_real_ekf.z;
    measurements.push_back(m);
    if(measurements.size() > MAX_TRAIL) measurements.erase(measurements.begin());



    //Marker观测线
    visualization_msgs::Marker line_measurements_Marker;
    line_measurements_Marker.header.stamp = header.stamp;
    line_measurements_Marker.header.frame_id = header.frame_id;
    line_measurements_Marker.ns = "measurements";
    line_measurements_Marker.id = 50;
    line_measurements_Marker.type = visualization_msgs::Marker::LINE_STRIP;
    line_measurements_Marker.action = visualization_msgs::Marker::ADD;
    line_measurements_Marker.scale.x = 0.05;

    line_measurements_Marker.color.r = 1.0;
    line_measurements_Marker.color.g = 0.0;
    line_measurements_Marker.color.b = 0.0;

    line_measurements_Marker.color.a = 0.5;

    if(measurements.size() >= 2){
    line_measurements_Marker.points = measurements;
    marker_pub.publish(line_measurements_Marker);
    }



    //预测线条
    visualization_msgs::Marker line_prediction_Marker;
    line_prediction_Marker.header.stamp = header.stamp;
    line_prediction_Marker.header.frame_id = header.frame_id;
    line_prediction_Marker.ns = "predictions";
    line_prediction_Marker.id = 60;
    line_prediction_Marker.type = visualization_msgs::Marker::LINE_STRIP;
    line_prediction_Marker.action = visualization_msgs::Marker::ADD;
    line_prediction_Marker.scale.x = 0.02;
    if(valid){//有效就绿色
        line_prediction_Marker.color.r = 0.0;
        line_prediction_Marker.color.g = 1.0;
        line_prediction_Marker.color.b = 0.0;
    }
    else{//无效就黄色
        line_prediction_Marker.color.r = 1.0;
        line_prediction_Marker.color.g = 1.0;
        line_prediction_Marker.color.b = 0.0;
    }
    line_prediction_Marker.color.a = 1.0;

    if(predictions.size() >= 2){
    line_prediction_Marker.points = predictions;
    marker_pub.publish(line_prediction_Marker);
}
    
}




void ekf_test02::stop(){
    first = true;
    has_target = false;
    tracking = false;
    last_useful_time = 0.0;
    valid = false;
    ROS_WARN("STOP called");

    //last_time_不清零，避免dt过大
    measurements.clear();
    predictions.clear();
    configureKalman();
}

void ekf_test02::life(){
    has_target = true;
    first = false;
    tracking = true;
    valid = true;
    ROS_WARN("LIFE called, id=%d", id);
    last_useful_time = now_time;
    id++;
    update();
}

void ekf_test02::msgcallback(const ft_detector::all::ConstPtr& msg){
    //ROS_INFO_THROTTLE(1.0, "ekf callback triggered");
    now_time = msg->header.stamp.toSec();
    if(first){
        last_time = now_time;
        first = false;
    }
    dt = std::abs(now_time - last_time);
    last_time = now_time;

    if(has_target){
    predicting(dt);
    }
    //有装甲板
    bool has_measurement = ekf_test02::option_same_armor(msg,see);


    if(!has_measurement){
        ROS_WARN_THROTTLE(1.0,"漏检，纯预测");
    }
    

    if(has_target && dt>lost_time){
        ROS_WARN("连续丢失 > %.2f 秒，轨迹重置！",lost_time);
        stop();

        //没有装甲板 没有对象无法命中
        if(!has_measurement){
            tracking = false;
            valid = false;
            return;
        }
    }
    //无轨迹无对象
    if(!has_target){
        if(!has_measurement){
            tracking = false;
            valid = false;
            return;
        }
    
    initEKF(see);
    life();
    publishTarget(msg -> header);

    return;
    }
    

    //有轨迹

    if(has_measurement){
        cv::Point3f p_pred_now;
        p_pred_now.x = center_pred.x - r * std::cos(theta_pred);
        p_pred_now.y = center_pred.y - r * std::sin(theta_pred);
        p_pred_now.z = center_pred.z;

        double distance = dist3(see,p_pred_now);
        if(distance > gate){
            ROS_WARN("观测偏离预测 %.3f > %.3f,重新捕获", distance, gate);
            stop();
            life();
            publishTarget(msg->header);
            return;
        }

        correcting(see,dt);
        last_useful_time = now_time;
        tracking = true;
        valid = true;
    }
    else{
        tracking = false;
        valid = false;
    }

    update();
    publishTarget(msg ->header);


}
