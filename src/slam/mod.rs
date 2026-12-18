//! LiDAR–inertial SLAM: a continuous-time trajectory, IMU biases, gravity and
//! anchored submaps estimated together by one incremental smoother, with
//! ICP-verified loop closures between submap anchors.
pub mod estimator;
pub mod factors;
pub mod graph;
pub mod isam2;
pub mod m3;
pub mod map;
pub mod place;
pub mod problem;
pub mod registration;
pub mod run;
#[cfg(test)]
mod sim_tests;
pub mod spline;

#[cfg(test)]
mod room;
