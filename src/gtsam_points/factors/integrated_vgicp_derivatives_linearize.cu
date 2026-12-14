// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#include <gtsam_points/factors/integrated_vgicp_derivatives.cuh>

#include <gtsam_points/cuda/kernels/linearized_system.cuh>

namespace gtsam_points {

namespace {

struct identity_linearization_transform {
  __device__ LinearizedSystem6 operator()(
    const thrust::pair<int, int>&,
    const LinearizedSystem6& linearized) const {
    //
    return linearized;
  }
};

struct relative_linearization_transform {
  __device__ RelativeLinearizedSystem6 operator()(const thrust::pair<int, int>&, const LinearizedSystem6& linearized) const {
    return {linearized.num_inliers, linearized.error, linearized.H_target, linearized.b_target};
  }
};

}  // namespace

void IntegratedVGICPDerivatives::issue_linearize(const Eigen::Isometry3f* d_x, LinearizedSystem6* d_output) {
  issue_linearize_transform_reduce(d_x, d_output, identity_linearization_transform(), LinearizedSystem6::zero());
}

void IntegratedVGICPDerivatives::issue_linearize_relative(const Eigen::Isometry3f* d_x, RelativeLinearizedSystem6* d_output) {
  const RelativeLinearizedSystem6 zero{0, 0.0f, Eigen::Matrix<float, 6, 6>::Zero(), Eigen::Matrix<float, 6, 1>::Zero()};
  issue_linearize_transform_reduce(d_x, d_output, relative_linearization_transform(), zero);
}

}  // namespace gtsam_points
