// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "tensor_fem.hpp"

#include <iostream>
#include <string>
#include <utility>

namespace tensor_fem
{

/**
 * @brief Keep one GLVis window open while a time-dependent solution advances.
 *
 * Call wants_frame before constructing a potentially expensive grid function.
 * Step zero and the final step are always shown; other steps follow cadence.
 * Connection failures disable this window without interrupting the solve.
 */
class GLVisTimeSeries
{
public:
  GLVisTimeSeries(const mfem::Mesh& mesh, std::string title,
                  bool enabled, size_t cadence)
    : mesh_(mesh), title_(std::move(title)), cadence_(cadence)
  {
    boba_always_assert(cadence_ > 0, "GLVis cadence must be positive.");
    if constexpr (!is_tensorfem_ci())
    {
      if (enabled)
      {
        socket_.open("localhost", 19916);
        connected_ = socket_.good();
        if (!connected_)
        {
          std::cerr << "Could not connect to GLVis on localhost:19916 for "
                    << title_ << ". Start `glvis` before using --visualize.\n";
        }
      }
    }
  }

  /** Return whether this step needs a grid function and a GLVis update. */
  bool wants_frame(size_t step, bool final = false) const
  {
    return connected_ && (step == 0 || final || step % cadence_ == 0);
  }

  /** Send the current solution and time through the persistent socket. */
  void show(const mfem::GridFunction& solution, double time, size_t step,
            bool final = false)
  {
    if (!wants_frame(step, final)) { return; }
    const std::string frame_title = title_ + " t=" + std::to_string(time);
    glvis_visualize(mesh_, solution, socket_, frame_title);
    if (!socket_.good())
    {
      connected_ = false;
      std::cerr << "GLVis connection closed for " << title_ << ".\n";
    }
  }

private:
  const mfem::Mesh& mesh_;
  std::string title_;
  size_t cadence_;
  mfem::socketstream socket_;
  bool connected_ = false;
};

} // namespace tensor_fem
