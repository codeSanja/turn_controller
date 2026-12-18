#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2/LinearMath/Matrix3x3.h"
#include "tf2/LinearMath/Quaternion.h"

using namespace std::chrono_literals;

class TurnController : public rclcpp::Node {
public:
  TurnController(int scene_number) : Node("turn_controller_node"), scene_number_(scene_number) {
    SelectWaypoints();
    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/odometry/filtered", 10,
        std::bind(&TurnController::odom_callback, this, std::placeholders::_1));
    timer_ = create_wall_timer(100ms, std::bind(&TurnController::control_loop, this));
    RCLCPP_INFO(get_logger(),
                "Turn controller started: scene = %d, %zu waypoints, Kp = %.2f, Ki = %.2f, "
                "Kd = %.2f, max turn speed = %.2f",
                scene_number_, waypoints_.size(), kp_, ki_, kd_, max_turn_speed_);
  }

private:
  void SelectWaypoints() {
    switch (scene_number_) {
    case 1:
      waypoints_ = {{0.0, 0.0, -0.984}, {0.0, 0.0, 0.928}, {0.0, 0.0, 0.768}};
      max_turn_speed_ = 1.5;
      break;
    case 2:
      waypoints_ = {{0.0, 0.0, -0.539}, {0.0, 0.0, -0.588}, {0.0, 0.0, 1.127}};
      max_turn_speed_ = 0.5;
      break;
    default:
      RCLCPP_ERROR(get_logger(), "Invalid Scene Number: %d", scene_number_);
    }
  }

  void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg) {
    tf2::Quaternion q(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y,
                      msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
    double roll, pitch;
    tf2::Matrix3x3(q).getRPY(roll, pitch, yaw_);
    odom_received_ = true;
  }

  double normalize(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
  }

  void control_loop() {
    if (!odom_received_) {
      return;
    }

    geometry_msgs::msg::Twist cmd;
    if (index_ >= waypoints_.size()) {
      cmd_vel_pub_->publish(cmd);
      RCLCPP_INFO(get_logger(), "All %zu waypoints done, final yaw = %.3f",
                  waypoints_.size(), yaw_);
      timer_->cancel();
      rclcpp::shutdown();
      return;
    }

    if (!segment_started_) {
      start_segment();
    }

    const double error = normalize(target_yaw_ - yaw_);

    if (!reached_ && std::abs(error) < tolerance_) {
      reached_ = true;
      const double seconds = (now() - segment_start_time_).seconds();
      RCLCPP_INFO(get_logger(), "Reached waypoint %zu in %.1f s: yaw = %.3f, error = %.3f",
                  index_ + 1, seconds, yaw_, error);
    }

    if (reached_) {
      pause_ticks_++;
      if (pause_ticks_ >= pause_ticks_max_) {
        cmd_vel_pub_->publish(cmd);
        RCLCPP_INFO(get_logger(), "Waypoint %zu settled: yaw = %.3f, error = %.3f",
                    index_ + 1, yaw_, error);
        index_++;
        segment_started_ = false;
        return;
      }
    }

    integral_ += dt_ * error;
    integral_ = std::clamp(integral_, -integral_max_, integral_max_);
    const double derivative = (error - prev_error_) / dt_;
    prev_error_ = error;

    const double p_term = kp_ * error;
    const double i_term = ki_ * integral_;
    const double d_term = kd_ * derivative;
    double turn_speed = p_term + i_term + d_term;
    turn_speed = std::clamp(turn_speed, -max_turn_speed_, max_turn_speed_);

    cmd.angular.z = turn_speed;
    cmd_vel_pub_->publish(cmd);

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 500,
                         "error = %.3f | P = %.3f, I = %.3f, D = %.3f -> turn speed = %.3f",
                         error, p_term, i_term, d_term, turn_speed);
  }

  void start_segment() {
    const double dphi = waypoints_[index_][2];
    if (index_ == 0) {
      target_yaw_ = yaw_;
    }
    target_yaw_ = normalize(target_yaw_ + dphi);
    integral_ = 0.0;
    prev_error_ = normalize(target_yaw_ - yaw_);
    reached_ = false;
    pause_ticks_ = 0;
    segment_start_time_ = now();
    segment_started_ = true;
    RCLCPP_INFO(get_logger(), "Waypoint %zu: dphi = %.3f -> target yaw = %.3f",
                index_ + 1, dphi, target_yaw_);
  }

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::TimerBase::SharedPtr timer_;

  int scene_number_;
  double yaw_ = 0.0;
  bool odom_received_ = false;

  std::vector<std::vector<double>> waypoints_;
  size_t index_ = 0;
  bool segment_started_ = false;
  bool reached_ = false;
  int pause_ticks_ = 0;
  const int pause_ticks_max_ = 30;
  rclcpp::Time segment_start_time_;
  double target_yaw_ = 0.0;

  const double kp_ = 1.5;
  const double ki_ = 0.1;
  const double kd_ = 0.4;
  const double dt_ = 0.1;
  double max_turn_speed_ = 1.5;
  const double integral_max_ = 0.5;
  const double tolerance_ = 0.01;
  double integral_ = 0.0;
  double prev_error_ = 0.0;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  int scene_number = 1;
  if (argc > 1) {
    scene_number = std::atoi(argv[1]);
  }
  auto node = std::make_shared<TurnController>(scene_number);
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}