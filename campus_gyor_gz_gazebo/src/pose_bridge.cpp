// Puts models of Gazebo where a ROS 2 topic says, all of them with one request to Gazebo.
//
//   in   /traffic/poses   tf2_msgs/msg/TFMessage, map frame, child_frame_id = name of the model
//
// For what moves without physics, the pedestrians and cyclists of the traffic. They are static models without collision:
// the physics leaves them alone, and Gazebo needs a tenth of what a body with velocity commands of its own costs
// (50 people at 20 Hz: 0.1 instead of 1.1 processor cores). ros_gz_bridge knows no such service.

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <ignition/msgs/boolean.pb.h>
#include <ignition/msgs/pose_v.pb.h>
#include <ignition/transport/Node.hh>
#include <rclcpp/rclcpp.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

class PoseBridge : public rclcpp::Node
{
public:
  PoseBridge()
  : Node("pose_bridge"), service_("/world/" + declare_parameter("world", "campus_gyor") + "/set_pose_vector")
  {
    answer_ = [this](const ignition::msgs::Boolean & reply, const bool result) {
        --open_;
        if (!result || !reply.data()) {RCLCPP_WARN_ONCE(get_logger(), "Gazebo did not take the poses");}
      };
    poses_ = create_subscription<tf2_msgs::msg::TFMessage>(
      "/traffic/poses", 1, [this](tf2_msgs::msg::TFMessage::ConstSharedPtr msg) {send(*msg);});
  }

private:
  void send(const tf2_msgs::msg::TFMessage & msg)
  {
    if (open_ > 3) {                                   // Gazebo is not there (yet), or busy: do not pile them up
      std::vector<ignition::transport::ServicePublisher> there;
      if (!node_.ServiceInfo(service_, there) || there.empty() || ++skipped_ < 20) {return;}
      open_ = 0;
    }
    skipped_ = 0;
    ignition::msgs::Pose_V request;
    for (const auto & t : msg.transforms) {
      const auto & p = t.transform.translation;
      const auto & q = t.transform.rotation;
      auto * pose = request.add_pose();
      pose->set_name(t.child_frame_id);
      pose->mutable_position()->set_x(p.x);
      pose->mutable_position()->set_y(p.y);
      pose->mutable_position()->set_z(p.z);
      pose->mutable_orientation()->set_x(q.x);
      pose->mutable_orientation()->set_y(q.y);
      pose->mutable_orientation()->set_z(q.z);
      pose->mutable_orientation()->set_w(q.w);
    }
    ++open_;
    node_.Request(service_, request, answer_);
  }

  const std::string service_;
  std::atomic<int> open_{0};                           // requests without an answer
  int skipped_ = 0;
  std::function<void(const ignition::msgs::Boolean &, const bool)> answer_;
  ignition::transport::Node node_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr poses_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PoseBridge>());
  rclcpp::shutdown();
  return 0;
}
