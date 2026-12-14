// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>

#include <stdexcept>
#include <typeinfo>
#include <utility>

#include <cuda_runtime.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>

#include <gtsam_points/cuda/kernels/linearized_system.cuh>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>
#include <gtsam_points/factors/integrated_vgicp_derivatives.cuh>

namespace gtsam_points {

IntegratedVGICPFactorGPU::IntegratedVGICPFactorGPU(
  gtsam::Key target_key,
  gtsam::Key source_key,
  const GaussianVoxelMap::ConstPtr& target,
  const PointCloud::ConstPtr& source,
  CUstream_st* stream,
  std::shared_ptr<TempBufferManager> temp_buffer)
: gtsam_points::NonlinearFactorGPU(gtsam::KeyVector{target_key, source_key}),
  is_binary(true),
  fixed_target_pose(Eigen::Isometry3f::Identity()),
  target(std::dynamic_pointer_cast<const gtsam_points::GaussianVoxelMapGPU>(target)),
  source(source),
  derivatives(new IntegratedVGICPDerivatives(this->target, source, stream, temp_buffer)),
  linearized(false),
  linearization_point(Eigen::Isometry3f::Identity()) {
  //
  if (!source->points_gpu) {
    std::cerr << "error: GPU source points have not been allocated!!" << std::endl;
    abort();
  }

  if (!source->covs_gpu) {
    std::cerr << "error: GPU source covs have not been allocated!!" << std::endl;
    abort();
  }

  if (!this->target) {
    std::cerr << "error: GPU target voxels have not been created!!" << std::endl;
    abort();
  }
}

IntegratedVGICPFactorGPU::IntegratedVGICPFactorGPU(
  const gtsam::Pose3& fixed_target_pose,
  gtsam::Key source_key,
  const GaussianVoxelMap::ConstPtr& target,
  const PointCloud::ConstPtr& source,
  CUstream_st* stream,
  std::shared_ptr<TempBufferManager> temp_buffer)
: gtsam_points::NonlinearFactorGPU(gtsam::KeyVector{source_key}),
  is_binary(false),
  fixed_target_pose(fixed_target_pose.matrix().cast<float>()),
  target(std::dynamic_pointer_cast<const GaussianVoxelMapGPU>(target)),
  source(source),
  derivatives(new IntegratedVGICPDerivatives(this->target, source, stream, temp_buffer)),
  linearized(false),
  linearization_point(Eigen::Isometry3f::Identity()) {
  //
  if (!source->points_gpu) {
    std::cerr << "error: GPU source points have not been allocated!!" << std::endl;
    abort();
  }

  if (!source->covs_gpu) {
    std::cerr << "error: GPU source covs have not been allocated!!" << std::endl;
    abort();
  }

  if (!this->target) {
    std::cerr << "error: GPU target voxels have not been created!!" << std::endl;
    abort();
  }
}

IntegratedVGICPFactorGPU::~IntegratedVGICPFactorGPU() {}

void IntegratedVGICPFactorGPU::print(const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << s << "IntegratedVGICPFactorGPU";
  if (is_binary) {
    std::cout << "(" << keyFormatter(this->keys()[0]) << ", " << keyFormatter(this->keys()[1]) << ")" << std::endl;
  } else {
    std::cout << "(fixed, " << keyFormatter(this->keys()[0]) << ")" << std::endl;
  }

  std::cout << "target_resolusion=" << target->voxel_resolution() << ", |source|=" << frame::size(*source) << "pts" << std::endl;
}

size_t IntegratedVGICPFactorGPU::memory_usage() const {
  return sizeof(*this) + sizeof(IntegratedVGICPDerivatives);
}

size_t IntegratedVGICPFactorGPU::memory_usage_gpu() const {
  if (!derivatives->caches_inliers()) return 0;
  return sizeof(Eigen::Isometry3f) + sizeof(int) + sizeof(int) * derivatives->get_num_inliers();
}

void IntegratedVGICPFactorGPU::disable_inlier_cache() {
  derivatives->disable_inlier_cache();
}

void IntegratedVGICPFactorGPU::enable_relative_linearization() {
  if (!is_binary || typeid(*this) != typeid(IntegratedVGICPFactorGPU) || typeid(*derivatives) != typeid(IntegratedVGICPDerivatives)) {
    throw std::logic_error("Relative linearization requires a standard binary VGICP factor");
  }
  if (linearized || linearization_result) {
    throw std::logic_error("Enable relative linearization before the first linearization");
  }
  relative_linearization = true;
}

bool IntegratedVGICPFactorGPU::has_cached_error(const gtsam::Values& values) const {
  return relative_linearization && error_from_linearization && evaluation_result && linearization_point.matrix() == calc_delta(values).matrix();
}

void IntegratedVGICPFactorGPU::set_enable_offloading(bool enable) {
  derivatives->set_enable_offloading(enable);
}

void IntegratedVGICPFactorGPU::set_enable_surface_validation(bool enable) {
  derivatives->set_enable_surface_validation(enable);
}

void IntegratedVGICPFactorGPU::set_inlier_update_thresh(double trans, double angle) {
  derivatives->set_inlier_update_thresh(trans, angle);
}

int IntegratedVGICPFactorGPU::num_inliers() const {
  return derivatives->get_num_inliers();
}

double IntegratedVGICPFactorGPU::inlier_fraction() const {
  return derivatives->get_num_inliers() / static_cast<double>(frame::size(*source));
}

gtsam::NonlinearFactor::shared_ptr IntegratedVGICPFactorGPU::clone() const {
  if (typeid(*derivatives) != typeid(IntegratedVGICPDerivatives)) {
    throw std::logic_error(
      "A derived IntegratedVGICPFactorGPU with custom derivatives must override clone() and reinstall them");
  }

  IntegratedVGICPFactorGPU::shared_ptr copy;
  if (is_binary) {
    copy = gtsam::make_shared<IntegratedVGICPFactorGPU>(keys()[0], keys()[1], target, source);
  } else {
    copy = gtsam::make_shared<IntegratedVGICPFactorGPU>(gtsam::Pose3(fixed_target_pose.cast<double>().matrix()), keys()[0], target, source);
  }
  if (!derivatives->caches_inliers()) copy->disable_inlier_cache();
  if (relative_linearization) copy->enable_relative_linearization();
  return copy;
}

size_t IntegratedVGICPFactorGPU::linearization_input_size() const {
  return sizeof(Eigen::Isometry3f);
}

size_t IntegratedVGICPFactorGPU::linearization_output_size() const {
  return relative_linearization ? sizeof(RelativeLinearizedSystem6) : sizeof(LinearizedSystem6);
}

size_t IntegratedVGICPFactorGPU::evaluation_input_size() const {
  return sizeof(Eigen::Isometry3f);
}

size_t IntegratedVGICPFactorGPU::evaluation_output_size() const {
  return sizeof(float);
}

Eigen::Isometry3f IntegratedVGICPFactorGPU::calc_delta(const gtsam::Values& values) const {
  if (!is_binary) {
    gtsam::Pose3 source_pose = values.at<gtsam::Pose3>(keys_[0]);
    gtsam::Pose3 delta = gtsam::Pose3(fixed_target_pose.inverse().cast<double>().matrix()) * source_pose;
    return Eigen::Isometry3f(delta.matrix().cast<float>());
  }

  gtsam::Pose3 target_pose = values.at<gtsam::Pose3>(keys_[0]);
  gtsam::Pose3 source_pose = values.at<gtsam::Pose3>(keys_[1]);
  gtsam::Pose3 delta = target_pose.inverse() * source_pose;

  return Eigen::Isometry3f(delta.matrix().cast<float>());
}

double IntegratedVGICPFactorGPU::error(const gtsam::Values& values) const {
  double err;
  if (evaluation_result) {
    err = evaluation_result.value();
    evaluation_result = {};
  } else {
    std::cerr << "warning: computing error in sync mode seriously affects the processing speed!!" << std::endl;

    if (!linearized) {
      linearize(values);
    }

    Eigen::Isometry3f evaluation_point = calc_delta(values);
    err = derivatives->compute_error(linearization_point, evaluation_point);
  }

  return err;
}

gtsam::GaussianFactor::shared_ptr IntegratedVGICPFactorGPU::linearize(const gtsam::Values& values) const {
  linearized = true;
  if (relative_linearization && linearization_result) {
    // Right perturbations in [rotation, translation] order give J_source = -J_target Ad(T_target_source).
    // Expand once per pair in double precision, using the same symmetric H as the HessianFactor.
    const auto result = std::move(linearization_result);
    const gtsam::Matrix6 A = gtsam::Pose3(linearization_point.cast<double>().matrix()).AdjointMap();
    const gtsam::Matrix6 H = result->H_target.cast<double>().selfadjointView<Eigen::Upper>();
    const gtsam::Vector6 b = result->b_target.cast<double>();
    const gtsam::Matrix6 HA = H * A;
    return gtsam::make_shared<gtsam::HessianFactor>(keys_[0], keys_[1], H, -HA, -b, A.transpose() * HA, A.transpose() * b, result->error);
  }
  linearization_point = calc_delta(values);

  LinearizedSystem6 l;

  if (linearization_result) {
    l = *linearization_result;
    linearization_result.reset();
  } else {
    std::cerr << "warning: performing linearization in sync mode seriously affects the processing speed!!" << std::endl;
    if (relative_linearization) evaluation_result.reset();
    l = derivatives->linearize(linearization_point);
  }

  gtsam::HessianFactor::shared_ptr factor;

  if (is_binary) {
    factor.reset(new gtsam::HessianFactor(
      keys_[0],
      keys_[1],
      l.H_target.cast<double>(),
      l.H_target_source.cast<double>(),
      -l.b_target.cast<double>(),
      l.H_source.cast<double>(),
      -l.b_source.cast<double>(),
      l.error));
  } else {
    factor.reset(new gtsam::HessianFactor(keys_[0], l.H_source.cast<double>(), -l.b_source.cast<double>(), l.error));
  }

  return factor;
}

void IntegratedVGICPFactorGPU::set_linearization_point(const gtsam::Values& values, void* lin_input_cpu) {
  // If -march=native is used and some GPU factor requests a storage size that causes memory misalignment,
  // the following lines that directly operates on the input buffer may cause segfaults
  Eigen::Isometry3f* linearization_point = reinterpret_cast<Eigen::Isometry3f*>(lin_input_cpu);
  *linearization_point = calc_delta(values);
}

void IntegratedVGICPFactorGPU::set_evaluation_point(const gtsam::Values& values, void* eval_input_cpu) {
  Eigen::Isometry3f* evaluation_point = reinterpret_cast<Eigen::Isometry3f*>(eval_input_cpu);
  *evaluation_point = calc_delta(values);
}

void IntegratedVGICPFactorGPU::issue_linearize(const void* lin_input_cpu, const void* lin_input_gpu, void* lin_output_gpu) {
  const auto& point = *static_cast<const Eigen::Isometry3f*>(lin_input_cpu);
  auto linearization_point_gpu = reinterpret_cast<const Eigen::Isometry3f*>(lin_input_gpu);

  derivatives->reset_inliers(point, linearization_point_gpu);
  if (relative_linearization) {
    linearization_point = point;
    derivatives->issue_linearize_relative(linearization_point_gpu, static_cast<RelativeLinearizedSystem6*>(lin_output_gpu));
  } else {
    derivatives->issue_linearize(linearization_point_gpu, static_cast<LinearizedSystem6*>(lin_output_gpu));
  }
}

void IntegratedVGICPFactorGPU::store_linearized(const void* lin_output_cpu) {
  if (relative_linearization) {
    const auto& reduced = *static_cast<const RelativeLinearizedSystem6*>(lin_output_cpu);
    linearization_result = std::make_unique<LinearizedSystem6>();
    linearization_result->num_inliers = reduced.num_inliers;
    linearization_result->error = reduced.error;
    linearization_result->H_target = reduced.H;
    linearization_result->b_target = reduced.b;
  } else {
    linearization_result = std::make_unique<LinearizedSystem6>(*static_cast<const LinearizedSystem6*>(lin_output_cpu));
  }
  evaluation_result = linearization_result->error;
  error_from_linearization = true;
  derivatives->update_inliers(linearization_result->num_inliers);
}

void IntegratedVGICPFactorGPU::issue_compute_error(
  const void* lin_input_cpu,
  const void* eval_input_cpu,
  const void* lin_input_gpu,
  const void* eval_input_gpu,
  void* eval_output_gpu) {
  //
  auto linearization_point = reinterpret_cast<const Eigen::Isometry3f*>(lin_input_cpu);
  auto evaluation_point = reinterpret_cast<const Eigen::Isometry3f*>(eval_input_cpu);

  auto linearization_point_gpu = reinterpret_cast<const Eigen::Isometry3f*>(lin_input_gpu);
  auto evaluation_point_gpu = reinterpret_cast<const Eigen::Isometry3f*>(eval_input_gpu);

  auto error_gpu = reinterpret_cast<float*>(eval_output_gpu);

  derivatives->issue_compute_error(linearization_point_gpu, evaluation_point_gpu, error_gpu);
}

void IntegratedVGICPFactorGPU::store_computed_error(const void* eval_output_cpu) {
  auto evaluated = reinterpret_cast<const float*>(eval_output_cpu);
  evaluation_result = *evaluated;
  error_from_linearization = false;
}

void IntegratedVGICPFactorGPU::sync() {
  derivatives->sync_stream();
}

void IntegratedVGICPFactorGPU::replace_derivatives(std::unique_ptr<IntegratedVGICPDerivatives> replacement) {
  if (!replacement) {
    throw std::invalid_argument("IntegratedVGICPFactorGPU derivatives replacement must not be null");
  }

  derivatives = std::move(replacement);
}
}  // namespace gtsam_points
