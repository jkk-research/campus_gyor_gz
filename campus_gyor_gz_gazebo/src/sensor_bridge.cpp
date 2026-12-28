// Lidars and cameras of Gazebo on ROS 2, the way those of the real cars give their data, their places (tf_static) and
// the clock.
//
// A scan of Gazebo is a perfect picture taken in one instant. The lidar of a car turns for a tenth of a second while
// the car moves, and it counts the photons that come back. So for every ray:
//   place    Gazebo measures along the middle of a pixel, up to 0.3 degrees beside the ray (steps of 10 cm on a road
//            20 m away); the plane through three neighbours gives the distance on the ray itself
//   light    reflectivity (<laser_retro> of the models, in %) / distance^2, but nearer than "full" it does not grow any
//            more: there the lidar sees a part of its spot only. Walls send back less at a flat angle, the ground does not
//   spot     lies stretched on a slanted surface: its light comes back over a longer time and is lost in the darkness.
//            This is why a road disappears so early
//   return   if there are more than LEAST photons; their number varies by its root. The less, the more the distance scatters
//   houses   (<laser_retro> 500 + their reflectivity) have windows and gaps where some of the rays get lost
//   leaves   (1000 + theirs) send back light from somewhere inside, or let the ray through
//   sweep    the points of a column as seen at its own time, from where the car was then. The picture is from the middle
//            of the turn, there the other cars are; the cloud comes at its end
// The numbers come from recordings of the real cars on the campus (2024 to 2026): how often rays return from the road at
// each distance, how bright they are, how the points of a standing car scatter.
//
// The clouds are those of the Ouster driver: its fields, rings from the top, columns clockwise in the order of time,
// header and t = 0 at the first column, 0 0 0 without a return. ambient stays 0. The pictures of the cameras get
// their noise here, that of Gazebo is the same in every picture.
//
// A sensor nobody listens to takes one picture a second. It cannot stop: Gazebo makes up for all it has missed.
// The clock ticks with 100 Hz, not with every step of the physics: each node with use_sim_time pays for each tick.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <ignition/math/Pose3.hh>
#include <ignition/msgs/clock.pb.h>
#include <ignition/msgs/double.pb.h>
#include <ignition/msgs/image.pb.h>
#include <ignition/msgs/odometry.pb.h>
#include <ignition/msgs/pointcloud_packed.pb.h>
#include <ignition/transport/Node.hh>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

using ignition::math::Quaterniond;
using ignition::math::Vector3d;

namespace
{
constexpr double DEGREE = M_PI / 180;
constexpr double IDLE = 1.0;            // [Hz] of a sensor nobody listens to
constexpr float ORDINARY = 25;          // [%] reflectivity of models without <laser_retro>
constexpr float PATCHY = 0.5;           // it varies within a surface by e^+-this ...
constexpr float UNEVEN = 0.064;         // ... and the cosine of the angle to the ray by this
constexpr float WALL = 0.4;             // part of the light a wall sends back at the flattest angle
constexpr float PULSE = 0.4;            // [m] of the spot along the ray are still one echo
constexpr float LEAST = 8;              // photons of a return
constexpr float ENOUGH = 13;            // photons that give a return 9 times out of 10, as in the data sheets
constexpr float FLICKER = 1.1;          // their number varies by this times its root
constexpr float MOST = 500;             // photons, more do not make the distance any more exact
constexpr float BRIGHTEST = 5600;       // intensity of road signs
constexpr float HOUSES = 500;           // <laser_retro> from here on: one ray out of six is lost ...
constexpr float GAPS = 1.0;             // ... where a normal distribution is above this
constexpr float LEAVES = 1000;          // <laser_retro> from here on, up to that of the road signs (2000)
constexpr float DEEP = 2.0;             // [m] into the leaves, on average
constexpr float THROUGH = 1.4;          // times this, and the ray gets through

template<class Header>
double seconds(const Header & header) {return header.stamp().sec() + header.stamp().nsec() * 1e-9;}

struct Point
{
  float x, y, z, intensity;
  uint32_t t;                           // [ns] after the stamp of the cloud
  uint16_t reflectivity, ring, ambient, unused;
  uint32_t range;                       // [mm]
};

// Where a car was lately, after its odometry
class Path
{
public:
  void add(const ignition::msgs::Odometry & msg)
  {
    const auto & p = msg.pose().position();
    const auto & q = msg.pose().orientation();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!poses_.empty() && seconds(msg.header()) <= poses_.back().t) {poses_.clear();}     // the simulation was reset
    poses_.push_back({seconds(msg.header()), {p.x(), p.y(), p.z()}, {q.w(), q.x(), q.y(), q.z()}});
    if (poses_.size() > 100) {poses_.pop_front();}
    moved_.notify_all();
  }

  // Until the odometry has come to t. Not for long: the simulation may be paused
  void wait(double t)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    moved_.wait_for(lock, std::chrono::seconds(1), [&] {return poses_.empty() || poses_.back().t >= t || poses_.back().t < t - 1;});
  }

  // The pose at t1 in the frame of the pose at t0
  bool between(double t0, double t1, Vector3d & shift, Quaterniond & turn)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (poses_.size() < 2) {return false;}
    const Pose a = at(t0), b = at(t1);
    shift = a.q.RotateVectorReverse(b.p - a.p);
    turn = a.q.Inverse() * b.q;
    return shift.Length() < 50 * (t1 - t0);                    // not the jump to the starting place
  }

private:
  struct Pose
  {
    double t;
    Vector3d p;
    Quaterniond q;
  };

  Pose at(double t) const                                      // after the last pose: on with the same speed
  {
    size_t i = 1;
    while (i + 1 < poses_.size() && poses_[i].t < t) {++i;}
    const Pose & a = poses_[i - 1], & b = poses_[i];
    const double s = std::clamp((t - a.t) / (b.t - a.t), 0.0, 5.0);
    return {t, a.p + (b.p - a.p) * s, Quaterniond::Slerp(s, a.q, b.q, true)};
  }

  std::mutex mutex_;
  std::condition_variable moved_;
  std::deque<Pose> poses_;
};

// A sensor of Gazebo with a thread of its own, which works on the newest picture and leaves out what it has no time for
class Sensor
{
public:
  Sensor(rclcpp::Node & node, const std::string & name)
  : gz(node.declare_parameter<std::string>(name + ".gz")), topic(node.declare_parameter<std::string>(name + ".topic")),
    frame(node.declare_parameter<std::string>(name + ".frame")), rate(node.declare_parameter(name + ".rate", 10.0)),
    now(rate)
  {
    const auto pose = node.declare_parameter<std::vector<double>>(name + ".pose");
    place = {pose.at(0), pose.at(1), pose.at(2)};
    turned = Quaterniond(0, pose.size() > 4 ? pose[4] * DEGREE : 0, pose.at(3) * DEGREE);
  }

  virtual ~Sensor() = default;
  virtual size_t listeners() const = 0;
  virtual Quaterniond axes() const {return turned;}            // of the frame of its data

  void start() {thread_ = std::thread([this] {run();});}

  void stop()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    thread_.join();
  }

  void take(const char * data, size_t size)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      next_.assign(data, size);
      fresh_ = true;
    }
    wake_.notify_one();
  }

  const std::string gz, topic, frame;
  const double rate;                    // [Hz] as wanted and
  double now;                           // as asked for last
  Vector3d place;                       // on the car
  Quaterniond turned;

protected:
  virtual void work(const std::string & data) = 0;
  static inline std::mutex sending;     // one after the other: of 4 MB at once listeners with best effort lose a part

private:
  void run()
  {
    std::string data;
    for (;; ) {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [this] {return fresh_ || stop_;});
      if (stop_) {return;}
      data.swap(next_);
      fresh_ = false;
      lock.unlock();
      work(data);
    }
  }

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::string next_;
  bool fresh_ = false, stop_ = false;
};

class Lidar : public Sensor
{
public:
  Lidar(rclcpp::Node & node, const std::string & name, std::shared_ptr<Path> path, bool ideal)
  : Sensor(node, name), path_(std::move(path))
  {
    const auto number = [&](const char * key) {return node.declare_parameter<double>(name + "." + key);};
    const auto row = [&](const char * key) {return node.declare_parameter<std::vector<double>>(name + "." + key);};
    lines_ = node.declare_parameter<int>(name + ".lines");
    columns_ = node.declare_parameter<int>(name + ".columns");
    const auto range = row("range"), spot = row("spot"), noise = row("noise");
    const double full = number("full");
    const float real = ideal ? 0 : 1;                          // whether anything is left to chance
    sweep_ = real * number("sweep");
    photons_ = ENOUGH / 10 * range.at(2) * range.at(2);        // of the reflectivity 1 % at a distance of 1 m
    full_ = full * full;
    least_ = real * LEAST;
    flicker_ = real * FLICKER;
    uneven_ = real * UNEVEN;
    deep_ = real * DEEP;
    gaps_ = ideal ? 100 : GAPS;
    for (int i : {0, 1}) {spot_[i] = spot.at(i), noise_[i] = std::pow(real * noise.at(i), 2);}
    rays(number("width"), number("down") * DEGREE, number("up") * DEGREE);
    for (auto * a : {&distance_, &signal_, &bright_}) {a->resize(columns_);}
    for (int i = 0; i < columns_; ++i) {time_.push_back(sweep_ * 1e9 * i / columns_);}

    std::mt19937 random(std::hash<std::string>()(name));
    std::normal_distribution<float> gauss;
    chance_.resize(CHANCES + columns_);
    for (float & g : chance_) {g = gauss(random);}
    patch_ = depth_ = chance_;
    for (float & g : patch_) {g = std::exp(real * PATCHY * g);}
    for (float & g : depth_) {g = -std::log(0.5f * std::erfc(g / std::sqrt(2.f)));}   // exponential, 1 on average

    using Field = sensor_msgs::msg::PointField;
    const auto field = [this](const char * is, size_t offset, uint8_t type) {
        Field f;
        f.name = is, f.offset = offset, f.datatype = type, f.count = 1;
        cloud_.fields.push_back(f);
      };
    field("x", offsetof(Point, x), Field::FLOAT32);
    field("y", offsetof(Point, y), Field::FLOAT32);
    field("z", offsetof(Point, z), Field::FLOAT32);
    field("intensity", offsetof(Point, intensity), Field::FLOAT32);
    field("t", offsetof(Point, t), Field::UINT32);
    field("reflectivity", offsetof(Point, reflectivity), Field::UINT16);
    field("ring", offsetof(Point, ring), Field::UINT16);
    field("ambient", offsetof(Point, ambient), Field::UINT16);
    field("range", offsetof(Point, range), Field::UINT32);
    cloud_.header.frame_id = frame;
    cloud_.height = lines_;
    cloud_.width = columns_;
    cloud_.point_step = sizeof(Point);
    cloud_.row_step = columns_ * sizeof(Point);
    cloud_.is_dense = true;
    cloud_.data.resize(lines_ * cloud_.row_step);
    publisher_ = node.create_publisher<sensor_msgs::msg::PointCloud2>(topic, 5);
  }

  size_t listeners() const override {return publisher_->get_subscription_count();}

private:
  static constexpr int CHANCES = 1 << 16;

  // Direction of every ray (d), and of the pixel Gazebo takes for it (p), in the order of the cloud. The arrays have
  // a margin of beside_ columns and above_ rows, for the neighbours of the outer rays.
  void rays(double width, double down, double up)
  {
    const bool circle = width >= 360;
    const double side = width * DEGREE / 2 * (1 - 1.0 / columns_);
    // pictures of 90 degrees, their pixels as in Ogre2GpuRays::ConfigureCamera
    const double least = std::max(std::floor(M_PI / 2 / (2 * side) * columns_), lines_ > 1 ? std::floor(M_PI / 2 / (up - down) * lines_) : 0);
    int pixels = 128;
    while (pixels < 1024 && pixels < least) {pixels *= 2;}
    const double line = lines_ > 1 ? (up - down) / (lines_ - 1) : 1, column = 2 * side / (columns_ - 1);         // from one to the next
    // neighbours far enough for another pixel
    beside_ = std::ceil(1.3 * 2 / pixels / column);
    above_ = std::ceil(1.3 * 2 / pixels / line);
    stride_ = columns_ + 2 * beside_;
    const size_t all = stride_ * (lines_ + 2 * above_);
    for (auto * a : {&dx_, &dy_, &dz_, &px_, &py_, &pz_, &light_, &near_}) {a->assign(all, 0);}
    from_.resize(lines_ * columns_);

    const auto middle = [pixels](double a) {                   // of the pixel around -1 ... 1
        return (std::min(std::floor((a + 1) / 2 * pixels), pixels - 1.0) + 0.5) / pixels * 2 - 1;
      };
    for (int u = -above_; u < lines_ + above_; ++u) {
      for (int i = -beside_; i < columns_ + beside_; ++i) {
        // place in the scan of Gazebo: from below, from the right
        const int b = lines_ - 1 - std::clamp(u, 0, lines_ - 1);
        const int c = circle ? (i + columns_) % columns_ : std::clamp(i, 0, columns_ - 1);
        const int r = circle ? (columns_ / 2 - 1 - c + columns_) % columns_ : columns_ - 1 - c;
        const double v = down + b * line, h = -side + r * column;
        const Vector3d d(std::cos(v) * std::cos(h), std::cos(v) * std::sin(h), std::sin(v));
        // the face of the cube the ray goes through: front or back, up or down, left or right
        Vector3d p = d / d.Abs().Max();
        const double x = std::abs(d.X()), y = std::abs(d.Y()), z = std::abs(d.Z());
        if (x >= y && x >= z) {
          p = {p.X(), p.X() < 0 ? middle(p.Y()) : -middle(-p.Y()), -middle(-p.Z())};
        } else if (z >= y) {
          p = {p.Z() < 0 ? -middle(-p.X()) : middle(p.X()), -middle(-p.Y()), p.Z()};
        } else {
          p = {p.Y() > 0 ? middle(p.X()) : -middle(-p.X()), p.Y(), -middle(-p.Z())};
        }
        p.Normalize();
        const size_t k = index(u, i);
        dx_[k] = d.X(), dy_[k] = d.Y(), dz_[k] = d.Z();
        px_[k] = p.X(), py_[k] = p.Y(), pz_[k] = p.Z();
        if (u >= 0 && u < lines_ && i >= 0 && i < columns_) {from_[u * columns_ + i] = b * columns_ + r;}
      }
    }
    circle_ = circle;
  }

  size_t index(int u, int i) const {return (u + above_) * stride_ + i + beside_;}

  void work(const std::string & data) override
  {
    if (!listeners() || !scan_.ParseFromString(data) ||
      scan_.width() * scan_.height() != static_cast<unsigned>(lines_ * columns_))
    {
      return;
    }
    // near_ = 1 / distance, 0 without an echo: a plane is linear in it
    const char * points = scan_.data().data();
    for (int u = 0; u < lines_; ++u) {
      float * near = &near_[index(u, 0)], * light = &light_[index(u, 0)];
      for (int i = 0; i < columns_; ++i) {
        float p[5];
        std::memcpy(p, points + size_t{from_[u * columns_ + i]} * scan_.point_step(), sizeof(p));
        const float d2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        near[i] = d2 > 0 && d2 < 1e8f ? 1 / std::sqrt(d2) : 0;         // too near and too far are infinite
        light[i] = p[4] > 0 ? p[4] : ORDINARY;
      }
      if (circle_) {
        std::copy(near + columns_ - beside_, near + columns_, near - beside_);
        std::copy(near, near + beside_, near + columns_);
      }
    }

    const double taken = seconds(scan_.header());
    move(taken);
    std::lock_guard<std::mutex> lock(sending);
    const auto stamp = static_cast<int64_t>(std::llround(std::max(0.0, taken - sweep_ / 2) * 1e9));
    cloud_.header.stamp.sec = stamp / 1000000000;
    cloud_.header.stamp.nanosec = stamp % 1000000000;
    for (int u = 0; u < lines_; ++u) {
      measure(u, distance_.data(), signal_.data(), bright_.data());
      auto * out = reinterpret_cast<Point *>(cloud_.data.data() + u * cloud_.row_step);
      const float * dx = &dx_[index(u, 0)], * dy = &dy_[index(u, 0)], * dz = &dz_[index(u, 0)];
      for (int i = 0; i < columns_; ++i) {
        Point p{};
        p.t = time_[i];
        p.ring = u;
        if (distance_[i] > 0) {
          p.range = std::lrint(distance_[i] * 1000);
          const float r = p.range * 0.001f, x = r * dx[i], y = r * dy[i], z = r * dz[i];
          const auto & m = motion_[i];
          p.x = m[0] * x + m[1] * y + m[2] * z + m[3];
          p.y = m[4] * x + m[5] * y + m[6] * z + m[7];
          p.z = m[8] * x + m[9] * y + m[10] * z + m[11];
          p.intensity = signal_[i];
          // up to 100 in %, above for reflectors: 255 is 864 times as bright
          p.reflectivity = bright_[i] <= 100 ? bright_[i] : std::min(255.f, 100 + 16 * std::log2(bright_[i] / 100));
        }
        out[i] = p;
      }
    }
    publisher_->publish(cloud_);
  }

  // Distance (0: no return), light and brightness of a line. Without branches, so that the compiler takes four at once
  void measure(int u, float * __restrict distance, float * __restrict signal, float * __restrict bright)
  {
    const size_t k = index(u, 0);
    const float * near = &near_[k], * light = &light_[k];
    const float * px = &px_[k], * py = &py_[k], * pz = &pz_[k], * dx = &dx_[k], * dy = &dy_[k], * dz = &dz_[k];
    const auto from = [this](const std::vector<float> & chances) {return &chances[random_() % CHANCES];};
    const float * scatter = from(chance_), * count = from(chance_), * bump = from(chance_), * patch = from(patch_), * depth = from(depth_);
    const int b = beside_, a = above_ * stride_;
    const float photons = photons_, full = full_, least = least_, flicker = flicker_, uneven = uneven_, deep = deep_, gaps = gaps_;
    const float spot = spot_[0], wider = spot_[1], noise = noise_[0], more = noise_[1];
    for (int i = 0; i < columns_; ++i) {
      // of the neighbours on both sides the one on the same surface
      const float n = near[i], n1 = near[i + b], n2 = near[i - b], n3 = near[i + a], n4 = near[i - a];
      const float x1 = px[i + b], y1 = py[i + b], z1 = pz[i + b], x2 = px[i - b], y2 = py[i - b], z2 = pz[i - b];
      const float x3 = px[i + a], y3 = py[i + a], z3 = pz[i + a], x4 = px[i - a], y4 = py[i - a], z4 = pz[i - a];
      const bool right = std::abs(n1 - n) <= std::abs(n2 - n), below = std::abs(n3 - n) <= std::abs(n4 - n);
      const float s = right ? n1 : n2, sx = right ? x1 : x2, sy = right ? y1 : y2, sz = right ? z1 : z2;
      const float t = below ? n3 : n4, tx = below ? x3 : x4, ty = below ? y3 : y4, tz = below ? z3 : z4;
      // m with m * direction = 1 / distance for all three
      const float cx = sy * tz - sz * ty, cy = sz * tx - sx * tz, cz = sx * ty - sy * tx;
      const float scale = 1 / (px[i] * cx + py[i] * cy + pz[i] * cz);
      const float mx = scale * (n * cx + s * (ty * pz[i] - tz * py[i]) + t * (py[i] * sz - pz[i] * sy));
      const float my = scale * (n * cy + s * (tz * px[i] - tx * pz[i]) + t * (pz[i] * sx - px[i] * sz));
      const float mz = scale * (n * cz + s * (tx * py[i] - ty * px[i]) + t * (px[i] * sy - py[i] * sx));
      const float on = mx * dx[i] + my * dy[i] + mz * dz[i], m2 = mx * mx + my * my + mz * mz;
      const bool flat = (on > 0.87f * n) & (on < 1.15f * n);  // no edge between them
      const float d = 1 / (flat ? on : n), d2 = std::max(d * d, full);
      const float cosine = std::min(std::max((flat ? on / std::sqrt(m2) : 0.5f) + uneven * bump[i], 0.02f), 1.f);
      const float level = flat ? mz * mz / m2 : 0;            // 1: ground, 0: wall
      // light
      const bool house = (light[i] >= HOUSES) & (light[i] < LEAVES), leaves = (light[i] >= LEAVES) & (light[i] < 2 * LEAVES - 1);
      const float rough = leaves ? 1 : WALL + (1 - WALL) * level;
      const float white = leaves ? (light[i] - LEAVES) * patch[i] : house ? (bump[i] > gaps ? 0 : light[i] - HOUSES) : light[i];
      const float back = white * patch[i] * (rough + (1 - rough) * cosine);
      const float along = (spot + wider * d) * std::sqrt(1 - cosine * cosine) / cosine / PULSE;
      const float sharp2 = 1 / (1 + along * along), sharp = std::sqrt(sharp2);
      const float all = photons * back / d2, peak = std::max(all * sharp, 1e-6f);
      const float seen = peak + flicker * std::sqrt(peak) * count[i];
      const float inside = leaves ? depth[i] : 0;
      const float scattered = std::sqrt((noise + more * (1 - sharp2)) / std::min(std::max(seen, LEAST), MOST)) * scatter[i];
      const float sum = all * std::sqrt(sharp) * std::max(seen, 0.f) / peak;                // less is lost of the whole
      distance[i] = (n > 0) & (seen > least) & (deep * inside <= THROUGH * DEEP) ? d + deep * inside + scattered : 0;
      signal[i] = sum / (1 + sum / BRIGHTEST);
      bright[i] = sum * d2 / photons;
    }
  }

  // For every column where its points were when the beam came by: motion_ * (point as of the time of the picture)
  void move(double taken)
  {
    motion_.assign(columns_, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0});
    if (sweep_ <= 0) {return;}
    path_->wait(taken + sweep_ / 2);
    Vector3d shift;
    Quaterniond turn;
    if (!path_->between(taken - sweep_ / 2, taken + sweep_ / 2, shift, turn)) {return;}
    shift = turned.RotateVectorReverse(turn * place + shift - place);          // of the car -> of the lidar
    turn = turned.Inverse() * turn * turned;
    Vector3d axis;
    double angle;
    turn.ToAxis(axis, angle);
    if (angle > M_PI) {angle -= 2 * M_PI;}
    for (int i = 0; i < columns_; ++i) {
      const double left = 0.5 - static_cast<double>(i) / columns_;                       // of the turn until the picture
      const Quaterniond q(axis, angle * left);
      const Vector3d x = q * Vector3d::UnitX, y = q * Vector3d::UnitY, z = q * Vector3d::UnitZ, d = shift * left;
      motion_[i] = {static_cast<float>(x.X()), static_cast<float>(y.X()), static_cast<float>(z.X()), static_cast<float>(d.X()),
        static_cast<float>(x.Y()), static_cast<float>(y.Y()), static_cast<float>(z.Y()), static_cast<float>(d.Y()),
        static_cast<float>(x.Z()), static_cast<float>(y.Z()), static_cast<float>(z.Z()), static_cast<float>(d.Z())};
    }
  }

  std::shared_ptr<Path> path_;
  bool circle_ = false;
  double sweep_ = 0;                    // [s]
  float photons_ = 0, full_ = 0, least_ = 0, flicker_ = 0, uneven_ = 0, deep_ = 0, gaps_ = 0;
  float spot_[2], noise_[2];
  int lines_ = 0, columns_ = 0, beside_ = 1, above_ = 1, stride_ = 0;
  std::vector<float> dx_, dy_, dz_, px_, py_, pz_, near_, light_, chance_, patch_, depth_, distance_, signal_, bright_;
  std::vector<uint32_t> time_;          // [ns] of a column after the first
  std::vector<uint32_t> from_;          // place of a point in the cloud of Gazebo
  std::vector<std::array<float, 12>> motion_;
  std::minstd_rand random_;
  ignition::msgs::PointCloudPacked scan_;
  sensor_msgs::msg::PointCloud2 cloud_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr publisher_;
};

class Camera : public Sensor
{
public:
  Camera(rclcpp::Node & node, const std::string & name, bool ideal)
  : Sensor(node, name)
  {
    const auto size = node.declare_parameter<std::vector<int64_t>>(name + ".image");
    image_.header.frame_id = info_.header.frame_id = frame;
    image_.width = info_.width = size.at(0);
    image_.height = info_.height = size.at(1);
    image_.encoding = "rgb8";
    image_.step = 3 * image_.width;
    const double f = image_.width / 2.0 / std::tan(node.declare_parameter<double>(name + ".width") * DEGREE / 2);
    const double x = image_.width / 2.0, y = image_.height / 2.0;
    info_.distortion_model = "plumb_bob";
    info_.d.assign(5, 0);
    info_.k = {f, 0, x, 0, f, y, 0, 0, 1};
    info_.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info_.p = {f, 0, x, 0, 0, f, y, 0, 0, 0, 1, 0};
    image_.data.resize(size_t{image_.step} * image_.height);
    const double noise = node.declare_parameter(name + ".noise", 0.0) * 255;
    if (noise > 0 && !ideal) {
      std::mt19937 random(std::hash<std::string>()(name));
      std::normal_distribution<> gauss(0, noise);
      grain_.resize(image_.data.size() + STARTS);
      for (int8_t & g : grain_) {g = std::clamp(std::lround(gauss(random)), -127l, 127l);}
    }
    images_ = node.create_publisher<sensor_msgs::msg::Image>(topic, 5);
    infos_ = node.create_publisher<sensor_msgs::msg::CameraInfo>(topic.substr(0, topic.rfind('/')) + "/camera_info", 5);
  }

  size_t listeners() const override {return images_->get_subscription_count() + infos_->get_subscription_count();}
  // x to the right, y down, z forward
  Quaterniond axes() const override {return turned * Quaterniond(-M_PI / 2, 0, -M_PI / 2);}

private:
  static constexpr int STARTS = 1 << 16;

  void work(const std::string & data) override
  {
    if (!listeners() || !picture_.ParseFromString(data) || picture_.data().size() != image_.data.size()) {return;}
    std::lock_guard<std::mutex> lock(sending);
    image_.header.stamp.sec = picture_.header().stamp().sec();
    image_.header.stamp.nanosec = picture_.header().stamp().nsec();
    info_.header.stamp = image_.header.stamp;
    const auto * in = reinterpret_cast<const uint8_t *>(picture_.data().data());
    uint8_t * out = image_.data.data();
    if (grain_.empty()) {
      std::memcpy(out, in, image_.data.size());
    } else {                                                   // from another start every time
      const int8_t * grain = &grain_[random_() % STARTS];
      for (size_t i = 0; i < image_.data.size(); ++i) {
        const int16_t v = in[i] + grain[i];
        out[i] = std::clamp<int16_t>(v, 0, 255);
      }
    }
    images_->publish(image_);
    infos_->publish(info_);
  }

  std::vector<int8_t> grain_;
  std::minstd_rand random_;
  ignition::msgs::Image picture_;
  sensor_msgs::msg::Image image_;
  sensor_msgs::msg::CameraInfo info_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr images_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr infos_;
};

class SensorBridge : public rclcpp::Node
{
public:
  SensorBridge()
  : Node("campus_gyor_sensor_bridge")
  {
    const double ticks = declare_parameter("clock", 100.0);
    const bool ideal = declare_parameter("ideal", false);
    if (ticks > 0) {
      auto clock = create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
      std::function<void(const ignition::msgs::Clock &)> tick = [clock, ticks, last = int64_t{-1}](const ignition::msgs::Clock & msg) mutable {
          const auto n = static_cast<int64_t>(std::floor((msg.sim().sec() + msg.sim().nsec() * 1e-9) * ticks + 1e-6));
          if (n == last) {return;}
          last = n;
          rosgraph_msgs::msg::Clock out;
          out.clock.sec = msg.sim().sec();
          out.clock.nanosec = msg.sim().nsec();
          clock->publish(out);
        };
      gz_.Subscribe("/clock", tick);
    }
    std::map<std::string, std::shared_ptr<Path>> paths;
    tf2_msgs::msg::TFMessage places;
    for (const auto & name : declare_parameter("sensors", std::vector<std::string>{})) {
      std::string messages = "ignition.msgs.Image";
      if (declare_parameter<std::string>(name + ".type") == "lidar") {
        const auto odom = declare_parameter<std::string>(name + ".odom");
        auto & path = paths[odom];
        if (!path) {
          path = std::make_shared<Path>();
          std::function<void(const ignition::msgs::Odometry &)> go = [path](const ignition::msgs::Odometry & msg) {path->add(msg);};
          gz_.Subscribe(odom, go);
        }
        sensors_.push_back(std::make_shared<Lidar>(*this, name, path, ideal));
        messages = "ignition.msgs.PointCloudPacked";
      } else {
        sensors_.push_back(std::make_shared<Camera>(*this, name, ideal));
      }
      const auto sensor = sensors_.back();                     // a call may still be on its way when the node ends
      geometry_msgs::msg::TransformStamped tf;
      tf.header.frame_id = name.substr(0, name.find('.')) + "/base_link";
      tf.child_frame_id = sensor->frame;
      tf.transform.translation.x = sensor->place.X();
      tf.transform.translation.y = sensor->place.Y();
      tf.transform.translation.z = sensor->place.Z();
      tf.transform.rotation.w = sensor->axes().W();
      tf.transform.rotation.x = sensor->axes().X();
      tf.transform.rotation.y = sensor->axes().Y();
      tf.transform.rotation.z = sensor->axes().Z();
      places.transforms.push_back(tf);
      sensor->start();
      gz_.SubscribeRaw(sensor->gz + (messages == "ignition.msgs.Image" ? "" : "/points"),
        [sensor](const char * data, size_t size, const ignition::transport::MessageInfo &) {sensor->take(data, size);}, messages);
    }
    if (!sensors_.empty()) {
      places_ = create_publisher<tf2_msgs::msg::TFMessage>("/tf_static", rclcpp::QoS(1).transient_local());
      places_->publish(places);
    }
    timer_ = create_wall_timer(std::chrono::milliseconds(500), [this] {pace();});
  }

  ~SensorBridge() override
  {
    for (const auto & topic : gz_.SubscribedTopics()) {gz_.Unsubscribe(topic);}
    for (auto & sensor : sensors_) {sensor->stop();}
  }

private:
  // Tells Gazebo how often each sensor has to work: when this changes, and every 5 s, for Gazebo may be a new one. Not
  // before it answers: what is asked too early reaches it in any order.
  void pace()
  {
    ++paces_;
    for (auto & sensor : sensors_) {
      const double rate = sensor->listeners() ? sensor->rate : std::min(IDLE, sensor->rate);
      std::vector<ignition::transport::ServicePublisher> servers;
      if ((rate != sensor->now || paces_ % 10 == 0) && gz_.ServiceInfo(sensor->gz + "/set_rate", servers)) {
        ignition::msgs::Double msg;
        msg.set_data(rate);
        gz_.Request(sensor->gz + "/set_rate", msg);
        sensor->now = rate;
      }
    }
  }

  int paces_ = 0;
  std::vector<std::shared_ptr<Sensor>> sensors_;
  rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr places_;
  rclcpp::TimerBase::SharedPtr timer_;
  ignition::transport::Node gz_;
};
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SensorBridge>());
  rclcpp::shutdown();
}
