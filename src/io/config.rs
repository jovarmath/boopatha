//! Sensor profile: one LiDAR, one IMU, their extrinsics and noise, an
//! optional evaluation reference and the SLAM settings.
use crate::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub bag: PathBuf,
    pub imu: Imu,
    pub lidar: Lidar,
    /// Optional offline reference for accuracy evaluation (`--reference`
    /// overrides it). CSV `t,x,y,z` (seconds, unix) or a `.traj` file
    /// (`#fields t,l,px,py,pz,qx,qy,qz,qw,...`, UTM/ENU, `t` in seconds since
    /// UTC midnight of the recording day). Never used for estimation.
    #[serde(default)]
    pub reference: Option<PathBuf>,
    /// Optional body→reference-frame extrinsic `[tx,ty,tz,qx,qy,qz,qw]`
    /// (from `/tf_static`) applied to `.traj` references so the compared
    /// trajectory is the body frame, not the reference marker/antenna.
    #[serde(default)]
    pub reference_frame_in_body: Option<[f64; 7]>,
    /// SLAM estimator settings.
    #[serde(default)]
    pub slam: crate::slam::estimator::Params,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Imu {
    pub topic: String,
    #[serde(default = "default_gyro_noise")]
    pub gyro_noise_density: f64,
    #[serde(default = "default_accel_noise")]
    pub accel_noise_density: f64,
    #[serde(default = "default_gyro_walk")]
    pub gyro_bias_random_walk: f64,
    #[serde(default = "default_accel_walk")]
    pub accel_bias_random_walk: f64,
    #[serde(default = "default_gravity")]
    pub gravity_m_s2: f64,
}
fn default_gyro_noise() -> f64 {
    1.5636343949698187e-3
}
fn default_accel_noise() -> f64 {
    3.993_957_088_823_881e-3
}
fn default_gyro_walk() -> f64 {
    3.564_031_869_636_761e-5
}
fn default_accel_walk() -> f64 {
    6.435_665_935_353_257e-5
}
fn default_gravity() -> f64 {
    9.80511
}
impl Default for Imu {
    fn default() -> Self {
        Self {
            topic: "/imu_correct".into(),
            gyro_noise_density: default_gyro_noise(),
            accel_noise_density: default_accel_noise(),
            gyro_bias_random_walk: default_gyro_walk(),
            accel_bias_random_walk: default_accel_walk(),
            gravity_m_s2: default_gravity(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Lidar {
    pub topic: String,
    /// Body to LiDAR translation followed by xyzw quaternion.
    pub body_to_lidar: [f64; 7],
    pub time_offset_s: f64,
    pub min_range_m: f64,
    pub max_range_m: f64,
    /// Half-extents of an exclusion box around the LiDAR origin (sensor
    /// frame): returns inside it are dropped at decode time, so the person
    /// carrying the instrument never enters registration or the map. An axis
    /// with extent 0 is unconstrained (e.g. `[0.5, 0.5, 0]` is a vertical
    /// column); all zeros (the default) disables the box.
    #[serde(default)]
    pub exclusion_box_m: [f64; 3],
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let config: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(frame) = &self.reference_frame_in_body {
            let q = &frame[3..];
            if frame.iter().any(|v| !v.is_finite())
                || (q.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-6
            {
                return Err("reference_frame_in_body must be finite with a unit quaternion".into());
            }
        }
        if [
            self.imu.gyro_noise_density,
            self.imu.accel_noise_density,
            self.imu.gyro_bias_random_walk,
            self.imu.accel_bias_random_walk,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || !self.imu.gravity_m_s2.is_finite()
            || !(9.7..9.9).contains(&self.imu.gravity_m_s2)
        {
            return Err(
                "IMU requires positive SI noise densities and a valid gravity magnitude".into(),
            );
        }
        if self.imu.topic.is_empty() || self.lidar.topic.is_empty() {
            return Err("sensor topics must be nonempty".into());
        }
        if self.imu.topic == self.lidar.topic {
            return Err("sensor topics must be distinct".into());
        }
        if !self.lidar.time_offset_s.is_finite()
            || self.lidar.time_offset_s.abs() > 1.
            || !self.lidar.min_range_m.is_finite()
            || self.lidar.min_range_m < 0.
            || !self.lidar.max_range_m.is_finite()
            || self.lidar.max_range_m <= self.lidar.min_range_m
            || self
                .lidar
                .exclusion_box_m
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid LiDAR clock offset, range limits or exclusion box".into());
        }
        if self.lidar.body_to_lidar.iter().any(|v| !v.is_finite()) {
            return Err("extrinsics must be finite".into());
        }
        let q = &self.lidar.body_to_lidar[3..];
        if (q.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-6 {
            return Err("LiDAR extrinsic requires a unit quaternion".into());
        }
        let p = &self.slam;
        if !(p.lidar_info_scale > 0. && p.lidar_info_scale <= 1.)
            || !(p.submap_distance_m > 0.)
            || !(p.loop_sigma_m > 0. && p.loop_sigma_deg > 0.)
            || !(p.loop_consistency_m > 0. && p.loop_consistency_deg > 0.)
            || !(p.anchor_sigma_m > 0. && p.anchor_sigma_deg > 0.)
            || !(p.loop_gate_m >= 0. && p.loop_gate_deg >= 0. && p.loop_drift_deg_per_m >= 0.)
            || !(p.imu_vibration_tau_s >= 0.)
            || !(p.reassociate_m >= 0.)
            || !(p.reassociate_deg >= 0.)
            || !(p.odom_sigma_m > 0. && p.odom_sigma_deg > 0. && p.tilt_sigma_deg > 0.)
            || !(p.odom_drift >= 0. && p.odom_drift_deg_per_m >= 0. && p.loop_drift >= 0.)
            || !(p.loop_reject_m > 0.)
            || !(p.marginalize_lag_s >= 0.)
            || !(p.min_knot_spacing_s > 0. && p.max_knot_spacing_s >= p.min_knot_spacing_s)
        {
            return Err("invalid SLAM settings".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("config")
            .join(name)
    }

    #[test]
    fn every_shipped_profile_loads() {
        for entry in
            std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("config")).unwrap()
        {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "json") {
                Config::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            }
        }
        let config = Config::load(&profile("demo.json")).unwrap();
        assert_eq!(config.imu.topic, "/imu");
        assert_eq!(config.lidar.topic, "/points");
        assert!(config.reference.is_some());
    }

    #[test]
    fn rejects_removed_sensors_and_invalid_values() {
        let base: serde_json::Value =
            serde_json::from_str(include_str!("../../config/demo.json")).unwrap();
        for removed in ["camera", "gnss", "learning", "drl"] {
            let mut json = base.clone();
            json[removed] = serde_json::json!({});
            assert!(serde_json::from_value::<Config>(json).is_err(), "{removed}");
        }
        let mut config: Config = serde_json::from_value(base.clone()).unwrap();
        config.lidar.exclusion_box_m = [-0.1, 0., 0.];
        assert!(config.validate().is_err());
        let mut config: Config = serde_json::from_value(base.clone()).unwrap();
        config.slam.lidar_info_scale = 0.;
        assert!(config.validate().is_err());
        let mut config: Config = serde_json::from_value(base).unwrap();
        config.reference_frame_in_body = Some([0., 0., 0., 0., 0., 0., 2.]);
        assert!(config.validate().is_err());
    }
}
