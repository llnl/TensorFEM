// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../examples/common.hpp"
#include "../include/tensorfem/sparse_matrices.hpp"

int main()
{
  boba::init();
  bool check = true;
  using Matrix = boba::Matrix<boba::host_space, double>;

  // Unsorted MFEM insertion and duplicate summation exercise the local adapter.
  mfem::SparseMatrix assembled(6, 8);
  assembled.Add(5, 7, 1.0e-6);
  assembled.Add(0, 0, 1.0);
  assembled.Add(0, 0, 3.0);
  assembled.Add(0, 7, -2.0);
  assembled.Add(0, 7, 2.0);
  assembled.Add(0, 6, -2.0);
  assembled.Finalize();
  const auto csr = tensor_fem::sparse_matrix_to_boba_csr(assembled);
  pass_or_fail_bool(check, csr.is_sorted());

  Matrix expected({6, 8});
  expected.fill_with_zeros();
  auto values = expected.view();
  values({0, 0}) = 4.0;
  values({0, 6}) = -2.0;
  values({5, 7}) = 1.0e-6;
  pass_or_fail(check, boba::norm_difference_frobenius(boba::to_dense(csr), expected), 1.0e-12);

  boba::finalize();
  return final_check(check);
}
