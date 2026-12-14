// MoveIt 2 collision sweep for the bimanual robot.
//
// Reads joint samples (12 values per row: left q0..q5, right q0..q5) from a CSV,
// checks every configuration with MoveIt 2's PlanningScene (FCL), classifies each
// contact as left self-collision / right self-collision / inter-arm collision, and
// writes the same CSV schema as `run_experiment --dump-config` so the two backends
// can be compared sample-by-sample with `compare_backends`.
//
// Parameters: robot_description, robot_description_semantic, samples_csv, output_csv
//
// NOTE: written against the MoveIt 2 Humble/Jazzy API. Not compiled in the authoring
// environment (no ROS installed there) -- build it with colcon before relying on it.

#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <moveit/collision_detection/collision_common.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>

namespace
{
const char* kHeader =
    "ql0,ql1,ql2,ql3,ql4,ql5,qr0,qr1,qr2,qr3,qr4,qr5,self_left,self_right,inter_arm";

bool startsWith(const std::string& s, const std::string& prefix)
{
  return s.compare(0, prefix.size(), prefix) == 0;
}
}  // namespace

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<rclcpp::Node>("collision_sweep", options);
  auto logger = node->get_logger();

  const std::string in_path = node->get_parameter("samples_csv").as_string();
  const std::string out_path = node->get_parameter("output_csv").as_string();

  robot_model_loader::RobotModelLoader loader(node, "robot_description");
  auto model = loader.getModel();
  if (!model)
  {
    RCLCPP_ERROR(logger, "could not load robot model from robot_description / robot_description_semantic");
    return 1;
  }
  planning_scene::PlanningScene scene(model);  // ACM initialised from the SRDF (adjacent pairs disabled)
  moveit::core::RobotState state(model);
  state.setToDefaultValues();

  const std::vector<std::string> left_joints = { "left_joint_1", "left_joint_2", "left_joint_3",
                                                 "left_joint_4", "left_joint_5", "left_joint_6" };
  const std::vector<std::string> right_joints = { "right_joint_1", "right_joint_2", "right_joint_3",
                                                  "right_joint_4", "right_joint_5", "right_joint_6" };

  std::ifstream in(in_path);
  if (!in)
  {
    RCLCPP_ERROR(logger, "cannot open %s", in_path.c_str());
    return 1;
  }
  std::ofstream out(out_path);
  out << kHeader << "\n";

  collision_detection::CollisionRequest req;
  req.contacts = true;
  req.max_contacts = 1000;
  req.max_contacts_per_pair = 1;

  std::string line;
  std::getline(in, line);  // header
  std::size_t n = 0, n_free = 0;
  while (std::getline(in, line))
  {
    std::stringstream ss(line);
    std::string cell;
    std::vector<double> q;
    while (std::getline(ss, cell, ','))
      q.push_back(std::stod(cell));
    if (q.size() < 12)
      continue;

    for (int i = 0; i < 6; ++i)
    {
      state.setVariablePosition(left_joints[i], q[i]);
      state.setVariablePosition(right_joints[i], q[6 + i]);
    }
    state.update();

    collision_detection::CollisionResult res;
    scene.checkSelfCollision(req, res, state);

    bool self_left = false, self_right = false, inter = false;
    for (const auto& kv : res.contacts)
    {
      const bool a_left = startsWith(kv.first.first, "left_"), b_left = startsWith(kv.first.second, "left_");
      if (a_left && b_left)
        self_left = true;
      else if (!a_left && !b_left)
        self_right = true;
      else
        inter = true;
    }
    n_free += (!self_left && !self_right && !inter);

    for (int i = 0; i < 12; ++i)
      out << q[i] << ",";
    out << self_left << "," << self_right << "," << inter << "\n";
    ++n;
  }
  RCLCPP_INFO(logger, "checked %zu configurations, %zu collision-free (%.1f%%)", n, n_free,
              n ? 100.0 * static_cast<double>(n_free) / static_cast<double>(n) : 0.0);
  rclcpp::shutdown();
  return 0;
}
