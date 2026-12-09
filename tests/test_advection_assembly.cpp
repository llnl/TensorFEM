// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../examples/common.hpp"
#include "../include/tensorfem/advection.hpp"

// MFEM reference for the weak derivative and upwind traces used before the API change.
mfem::SparseMatrix reference_matrix(mfem::FiniteElementSpace& fes,
                                    mfem::VectorCoefficient& velocity,
                                    mfem::AssemblyLevel level)
{
  mfem::BilinearForm form(&fes);
  form.SetAssemblyLevel(level);
  form.AddDomainIntegrator(new mfem::TransposeIntegrator(
    new mfem::ConvectionIntegrator(velocity, -1.0), 0));
  form.AddInteriorFaceIntegrator(new mfem::DGTraceIntegrator(velocity, 1.0, 0.5));
  form.AddBdrFaceIntegrator(new mfem::DGTraceIntegrator(velocity, 1.0, 0.5));
  form.Assemble();
  form.Finalize();
  return form.SpMat();
}

int main()
{
  boba::init();
  bool check = true;
  using Level = mfem::AssemblyLevel;
  for (int basis : {mfem::BasisType::GaussLegendre, mfem::BasisType::GaussLobatto})
  {
    auto mesh = mfem::Mesh::MakeCartesian2D(2, 2, mfem::Element::QUADRILATERAL);
    mfem::DG_FECollection fec(1, 2, basis);
    mfem::FiniteElementSpace fes(&mesh, &fec);
    for (double sign : {-1.0, 1.0})
    {
      auto x_velocity = [=](double, double) { return sign; };
      auto y_velocity = [=](double, double) { return -0.5 * sign; };
      mfem::VectorFunctionCoefficient velocity(2,
        [=](const mfem::Vector&, mfem::Vector& value)
        {
          value(0) = sign;
          value(1) = -0.5 * sign;
        });
      for (Level level : {Level::FULL, Level::LEGACY})
      {
        std::cout << "basis=" << basis << " sign=" << sign
                  << " level=" << static_cast<int>(level) << '\n';
        const auto expected = reference_matrix(fes, velocity, level);
        const auto core = tensor_fem::L_matrix_core(fes, velocity, level);
        const auto sparse = tensor_fem::L_matrix_2d_mfem(fes, x_velocity, y_velocity, level);
        const std::unique_ptr<mfem::SparseMatrix> core_error(mfem::Add(1.0, core, -1.0, expected));
        const std::unique_ptr<mfem::SparseMatrix> sparse_error(mfem::Add(1.0, sparse, -1.0, expected));
        pass_or_fail(check, core_error->MaxNorm(), 1.0e-12);
        pass_or_fail(check, sparse_error->MaxNorm(), 1.0e-12);
        if (level == Level::FULL)
        {
          const auto default_matrix = tensor_fem::L_matrix_2d_mfem(fes, x_velocity, y_velocity);
          const std::unique_ptr<mfem::SparseMatrix> error(mfem::Add(1.0, default_matrix, -1.0, expected));
          pass_or_fail(check, error->MaxNorm(), 1.0e-12);
        }

        const auto dense = tensor_fem::L_matrix_2d(fes, x_velocity, y_velocity, 1, 2, 2, level);
        const auto expected_dense = tensor_fem::mfem_ordering_to_tensorfem_ordering(
          tensor_fem::sparse_matrix_to_boba_matrix(expected), 2, 2, 2);
        pass_or_fail(check, boba::norm_difference_inf(dense, expected_dense), 1.0e-12);
        mfem::Vector input(fes.GetVSize()), output(fes.GetVSize());
        for (int i = 0; i < input.Size(); ++i) { input(i) = 0.25 + 0.1 * i; }
        expected.Mult(input, output);
        auto boba_input = tensor_fem::vector_to_boba_vector(input);
        auto boba_output = tensor_fem::vector_to_boba_vector(output);
        const auto tensor_input = tensor_fem::mfem_ordering_to_tensorfem_ordering(
          boba_input, 2, 2, 2);
        const auto tensor_output = tensor_fem::mfem_ordering_to_tensorfem_ordering(
          boba_output, 2, 2, 2);
        pass_or_fail(check, boba::norm_difference_inf(dense * tensor_input, tensor_output), 1.0e-12);
      }
    }

    auto mesh_1d = mfem::Mesh::MakeCartesian1D(2);
    mfem::DG_FECollection fec_1d(1, 1, basis);
    mfem::FiniteElementSpace fes_1d(&mesh_1d, &fec_1d);
    auto velocity_1d = [](double) { return 1.0; };
    const auto default_1d = tensor_fem::L_matrix_1d(fes_1d, velocity_1d, 1, 2);
    const auto legacy_1d = tensor_fem::L_matrix_1d(fes_1d, velocity_1d, 1, 2, Level::LEGACY);
    pass_or_fail(check, boba::norm_difference_inf(default_1d, legacy_1d), 1.0e-12);
  }
  boba::finalize();
  return final_check(check);
}
