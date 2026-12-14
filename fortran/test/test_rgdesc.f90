program test_rgdesc
  use, intrinsic :: iso_c_binding
  use rgdesc
  implicit none

  type(rgdesc_version_t) :: ver
  type(rgdesc_soap_config_t) :: soap_cfg
  type(rgdesc_pullback_config_t) :: pb_cfg
  type(rgdesc_plan) :: plan
  real(c_double) :: pos(3, 3)
  integer(c_int32_t) :: z(3)
  real(c_double), allocatable :: desc(:), jac_t(:, :), jvp(:), vjp(:), step(:)
  real(c_double) :: v_cart(9), lhs, rhs, residual
  logical :: clipped
  integer(c_int) :: status
  integer :: i

  ver = rgdesc_abi_version()
  if (ver%major /= 1_c_int32_t) error stop "ABI major mismatch"

  ! HCN molecule
  pos(:, 1) = [0.0_c_double, 0.0_c_double, 0.0_c_double]
  pos(:, 2) = [1.07_c_double, 0.0_c_double, 0.0_c_double]
  pos(:, 3) = [2.23_c_double, 0.15_c_double, -0.05_c_double]
  z = [1_c_int32_t, 6_c_int32_t, 7_c_int32_t]

  soap_cfg = rgdesc_soap_config_t()
  soap_cfg%cutoff = 4.0_c_double
  soap_cfg%max_radial = 4_c_int32_t
  soap_cfg%max_angular = 3_c_int32_t

  call plan%init_soap(soap_cfg, status)
  if (status /= RGDESC_OK) error stop "init_soap failed"

  call plan%eval_jacobian(pos, desc, jac_t, status, z)
  if (status /= RGDESC_OK) error stop "eval_jacobian failed"
  if (size(desc) <= 0) error stop "empty descriptor"

  ! Verify JVP / VJP adjoint identity <J v, u> == <v, J^T u>
  do i = 1, 9
    v_cart(i) = 0.1_c_double * real(i, c_double) - 0.4_c_double
  end do
  call plan%jvp(pos, v_cart, jvp, status, z)
  if (status /= RGDESC_OK) error stop "jvp failed"
  call plan%vjp(pos, desc, vjp, status, z)
  if (status /= RGDESC_OK) error stop "vjp failed"

  lhs = dot_product(jvp, desc)
  rhs = dot_product(v_cart, vjp)
  if (abs(lhs - rhs) > 1.0e-10_c_double) then
    print *, "Adjoint mismatch:", lhs, rhs
    error stop "JVP/VJP adjoint mismatch"
  end if

  ! Verify regularized pullback
  pb_cfg = rgdesc_pullback_config_t()
  call rgdesc_solve_pullback(jac_t, 0.01_c_double * desc, pb_cfg, step, residual, clipped, status)
  if (status /= RGDESC_OK) error stop "pullback failed"
  if (size(step) /= 9) error stop "unexpected step size"

  call plan%destroy()
  print *, "rgdesc Fortran parity tests PASSED (dim =", size(desc), ", |<Jv,u>-<v,JTu>| =", abs(lhs - rhs), ")"
end program test_rgdesc
