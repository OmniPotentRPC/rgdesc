program test_rgdesc
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan
  use, intrinsic :: iso_c_binding
  use rgdesc
  implicit none

  type(rgdesc_version_t) :: ver
  type(rgdesc_soap_config_t) :: soap_cfg
  type(rgdesc_ace_config_t) :: ace_cfg
  type(rgdesc_pair_config_t) :: pair_cfg
  type(rgdesc_steinhardt_config_t) :: st_cfg
  type(rgdesc_pullback_config_t) :: pb_cfg
  type(rgdesc_plan) :: plan, soap4_plan, ace_plan, morse_plan, invdist_plan
  type(rgdesc_plan) :: st_plan, empty_plan
  type(rgdesc_pullback_metric) :: empty_metric
  real(c_double) :: pos(3, 3)
  real(c_double), target :: pos4(3, 4)
  integer(c_int32_t) :: z(3)
  integer(c_int32_t), target :: z4(4), vocab4(3), l_vals(2)
  real(c_double), allocatable :: desc(:), jac_t(:, :), jvp(:), vjp(:), step(:)
  real(c_double) :: v_cart(9), lhs, rhs, residual
  real(c_double) :: eps, tol_jvp
  logical :: clipped
  integer(c_int) :: status
  integer :: i

  eps = epsilon(1.0_c_double)
  tol_jvp = scale(eps, 16)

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
  if (abs(lhs - rhs) > tol_jvp * (1.0_c_double + abs(lhs))) then
    print *, "Adjoint mismatch:", lhs, rhs
    error stop "JVP/VJP adjoint mismatch"
  end if

  ! Verify regularized pullback
  pb_cfg = rgdesc_pullback_config_t()
  call rgdesc_solve_pullback(jac_t, 0.01_c_double * desc, pb_cfg, step, &
      residual, clipped, status)
  if (status /= RGDESC_OK) error stop "pullback failed"
  if (size(step) /= 9) error stop "unexpected step size"
  call plan%destroy()

  ! Non-planar 4-atom geometry for exact 2nd-order AD & PullbackMetric parity
  pos4(:, 1) = [0.0_c_double, 0.0_c_double, 0.0_c_double]
  pos4(:, 2) = [1.35_c_double, 0.12_c_double, -0.08_c_double]
  pos4(:, 3) = [-0.45_c_double, 1.38_c_double, 0.31_c_double]
  pos4(:, 4) = [0.28_c_double, -0.52_c_double, 1.44_c_double]
  z4 = [6_c_int32_t, 7_c_int32_t, 1_c_int32_t, 1_c_int32_t]
  vocab4 = [1_c_int32_t, 6_c_int32_t, 7_c_int32_t]

  ! Uninitialized handle safety
  if (empty_plan%supports_second_order()) then
    error stop "uninitialized plan should report supports_second_order() == .false."
  end if
  if (abs(empty_metric%eff_damping()) > 0.0_c_double) then
    error stop "uninitialized metric eff_damping must be 0"
  end if
  if (.not. ieee_is_nan(empty_metric%oas_rho())) then
    error stop "uninitialized metric oas_rho must be NaN"
  end if
  if (abs(empty_metric%trace_gram()) > 0.0_c_double) then
    error stop "uninitialized metric trace_gram must be 0"
  end if
  if (empty_metric%free_dim() /= 0) error stop "uninitialized metric free_dim must be 0"
  if (empty_metric%n_dof() /= 0) error stop "uninitialized metric n_dof must be 0"

  ! 1. SOAP 2nd-order AD & PullbackMetric
  soap_cfg = rgdesc_soap_config_t()
  soap_cfg%cutoff = 4.0_c_double
  soap_cfg%smoothing_width = 0.5_c_double
  soap_cfg%gaussian_width = 0.35_c_double
  soap_cfg%max_radial = 3_c_int32_t
  soap_cfg%max_angular = 2_c_int32_t
  soap_cfg%normalization = RGDESC_NORM_NONE
  soap_cfg%species_vocab = c_loc(vocab4(1))
  soap_cfg%n_species = int(size(vocab4), c_size_t)
  call soap4_plan%init_soap(soap_cfg, status)
  if (status /= RGDESC_OK) error stop "init_soap (4-atom) failed"
  call verify_second_order_and_metric(soap4_plan, pos4, "SOAP", z4)
  call soap4_plan%destroy()

  ! 2. ACE 2nd-order AD & PullbackMetric
  ace_cfg = rgdesc_ace_config_t()
  ace_cfg%cutoff = 4.0_c_double
  ace_cfg%smoothing_width = 0.5_c_double
  ace_cfg%gaussian_width = 0.35_c_double
  ace_cfg%max_radial = 3_c_int32_t
  ace_cfg%max_angular = 2_c_int32_t
  ace_cfg%radial_basis = RGDESC_RADIAL_CHEBYSHEV
  ace_cfg%normalization = RGDESC_NORM_NONE
  ace_cfg%species_vocab = c_loc(vocab4(1))
  ace_cfg%n_species = int(size(vocab4), c_size_t)
  call ace_plan%init_ace(ace_cfg, status)
  if (status /= RGDESC_OK) error stop "init_ace failed"
  call verify_second_order_and_metric(ace_plan, pos4, "ACE", z4)
  call ace_plan%destroy()

  ! 3. Morse 2nd-order AD & PullbackMetric
  pair_cfg = rgdesc_pair_config_t()
  call morse_plan%init_morse(pair_cfg, status)
  if (status /= RGDESC_OK) error stop "init_morse failed"
  call verify_second_order_and_metric(morse_plan, pos4, "Morse")
  call morse_plan%destroy()

  ! 4. InvDist 2nd-order AD & PullbackMetric
  call invdist_plan%init_invdist(pair_cfg, status)
  if (status /= RGDESC_OK) error stop "init_invdist failed"
  call verify_second_order_and_metric(invdist_plan, pos4, "InvDist")
  call invdist_plan%destroy()

  ! 5. Steinhardt (smooth C2 q_l) 2nd-order AD & PullbackMetric
  l_vals = [4_c_int32_t, 6_c_int32_t]
  st_cfg = rgdesc_steinhardt_config_t()
  st_cfg%cutoff = 2.8_c_double
  st_cfg%smoothing_kind = RGDESC_SMOOTHING_POLYNOMIAL_C2
  st_cfg%smoothing_width = 1.0_c_double
  st_cfg%aggregation = RGDESC_AGG_PER_ATOM
  st_cfg%l_values = c_loc(l_vals(1))
  st_cfg%n_l_values = int(size(l_vals), c_size_t)
  call st_plan%init_steinhardt(st_cfg, status)
  if (status /= RGDESC_OK) error stop "init_steinhardt failed"
  call verify_second_order_and_metric(st_plan, pos4, "Steinhardt")
  call st_plan%destroy()

  print *, "rgdesc Fortran parity tests PASSED (dim =", size(desc), &
      ", |<Jv,u>-<v,JTu>| =", abs(lhs - rhs), ")"
  ! The arrays of a main program live until its end, where a leak checker counts them.
  deallocate(desc, jac_t, jvp, vjp, step)

contains

  subroutine center_tangent(raw, centered)
    real(c_double), intent(in) :: raw(:)
    real(c_double), intent(out) :: centered(:)
    integer :: n_at, ax, a
    real(c_double) :: mean_val

    n_at = size(raw) / 3
    centered = raw
    do ax = 1, 3
      mean_val = 0.0_c_double
      do a = 0, n_at - 1
        mean_val = mean_val + raw(3 * a + ax)
      end do
      mean_val = mean_val / real(n_at, c_double)
      do a = 0, n_at - 1
        centered(3 * a + ax) = centered(3 * a + ax) - mean_val
      end do
    end do
  end subroutine center_tangent

  subroutine verify_second_order_and_metric(tplan, tpos, label, tz)
    type(rgdesc_plan), intent(in) :: tplan
    real(c_double), intent(in), target :: tpos(:, :)
    character(len=*), intent(in) :: label
    integer(c_int32_t), intent(in), target, optional :: tz(:)

    integer, parameter :: n_at = 4
    integer, parameter :: nd = 3 * n_at
    real(c_double) :: u_raw(nd), v_raw(nd), w_raw(nd)
    real(c_double) :: u(nd), v(nd), w_tan(nd), u2(nd), v2(nd)
    real(c_double) :: v_small(nd), v_large(nd), v_zero(nd), u_twice(nd)
    real(c_double), target :: pos_p(3, n_at), pos_m(3, n_at)
    real(c_double) :: euc_grad(nd), hu(nd), hv(nd), a_ij
    real(c_double), allocatable :: d2_uv(:), d2_vu(:), jvp_p(:), jvp_m(:)
    real(c_double), allocatable :: w_desc(:), hwv(:)
    real(c_double), allocatable :: rgrad(:), gamma_uv(:), gamma_vu(:), gamma_vv(:)
    real(c_double), allocatable :: gamma_vw(:), step_retr(:), step_adap(:), pt_vec(:)
    real(c_double), allocatable :: rhvp_u(:), rhvp_v(:), gamma_f(:), adap_gamma_vv(:)
    real(c_double), allocatable, target :: custom_w(:)
    integer(c_int8_t), target :: frozen(nd)
    type(rgdesc_pullback_metric), target :: metric, metric_curv
    type(rgdesc_pullback_metric) :: metric_fixed
    type(rgdesc_pullback_metric), pointer :: adap_metric
    real(c_double) :: meps, tol_dual, tol_solve, cbrt_eps, fd_step, tol_fd, fd_val
    real(c_double) :: dual_lhs, dual_rhs, eff_lam, rho, tr_g
    real(c_double) :: ip_vv, ip_uu, norm_v, ip_u_rgrad, euc_ip
    real(c_double) :: kappa_retr, accel_retr, kappa_nc, radius_nc, accel_nc
    real(c_double) :: adap_norm_v, adap_kappa_nc, adap_radius_nc, adap_accel_nc
    real(c_double) :: sym_lhs, sym_rhs, k1, r1, a1, k2, r2, a2, net_t
    real(c_double) :: rate, s_small, s_large, eff_scale, lin_term, quad_term, expected_step
    real(c_double) :: step_scale, kappa_adap, radius_adap
    real(c_double) :: ric_uu, norm_ric, h_norm_ric, ric_2u, norm_ric_2u, h_norm_tmp
    real(c_double) :: ric_zero, norm_ric_zero
    real(c_double) :: scal_s, h_norm_sc, frob_sq, mean_k, expected_mean_k
    logical :: adap_clipped, oas_flat
    integer(c_int) :: st
    integer :: idx, jdx, ax, d_len, k_free

    meps = epsilon(1.0_c_double)
    ! 2^12 * eps (~9.09e-13 < 1.0e-12) for exact bilinear / adjoint identities.
    tol_dual = scale(meps, 12)
    ! 2^16 * eps (~1.46e-11) for Cholesky-factored pullback metric identities.
    tol_solve = scale(meps, 16)
    ! O(eps^(1/3)) optimal central FD step and derived FD tolerance.
    cbrt_eps = meps**(1.0_c_double / 3.0_c_double)
    fd_step = 0.25_c_double * cbrt_eps
    tol_fd = 4.0_c_double * cbrt_eps

    if (size(tpos, 1) /= 3 .or. size(tpos, 2) /= n_at) then
      error stop "unexpected position matrix shape"
    end if
    if (.not. tplan%supports_second_order()) then
      print *, "FAIL [", label, "]: supports_second_order returned .false."
      error stop "supports_second_order failed"
    end if

    u_raw = [0.14_c_double, -0.22_c_double, 0.09_c_double, &
        -0.18_c_double, 0.31_c_double, -0.11_c_double, &
        0.25_c_double, -0.07_c_double, 0.16_c_double, &
        -0.21_c_double, -0.02_c_double, -0.14_c_double]
    v_raw = [-0.09_c_double, 0.17_c_double, -0.24_c_double, &
        0.23_c_double, -0.13_c_double, 0.19_c_double, &
        -0.16_c_double, 0.28_c_double, -0.05_c_double, &
        0.02_c_double, -0.32_c_double, 0.10_c_double]
    w_raw = [0.11_c_double, 0.08_c_double, -0.15_c_double, &
        -0.20_c_double, 0.14_c_double, 0.22_c_double, &
        0.05_c_double, -0.26_c_double, 0.09_c_double, &
        0.04_c_double, 0.04_c_double, -0.16_c_double]
    call center_tangent(u_raw, u)
    call center_tangent(v_raw, v)
    call center_tangent(w_raw, w_tan)

    ! 1. Exact bilinear symmetry: D^2 Phi[u, v] == D^2 Phi[v, u]
    call tplan%directional_second_derivative(tpos, u, v, d2_uv, st, tz)
    if (st /= RGDESC_OK) error stop "directional_second_derivative(u, v) failed"
    call tplan%directional_second_derivative(tpos, v, u, d2_vu, st, tz)
    if (st /= RGDESC_OK) error stop "directional_second_derivative(v, u) failed"

    d_len = size(d2_uv)
    if (d_len <= 0 .or. size(d2_vu) /= d_len) error stop "unexpected d2 length"
    if (.not. all(ieee_is_finite(d2_uv))) error stop "non-finite d2_uv"
    if (.not. all(ieee_is_finite(d2_vu))) error stop "non-finite d2_vu"
    do idx = 1, d_len
      if (.not. (abs(d2_uv(idx) - d2_vu(idx)) <= tol_dual * (1.0_c_double + abs(d2_uv(idx))))) then
        print *, "FAIL [", label, "]: D2 symmetry mismatch at", idx, d2_uv(idx), d2_vu(idx)
        error stop "D2 bilinear symmetry failed"
      end if
    end do

    ! Central FD check of D^2 Phi[u, v] against JVP
    pos_p = tpos + fd_step * reshape(u, [3, n_at])
    pos_m = tpos - fd_step * reshape(u, [3, n_at])
    call tplan%jvp(pos_p, v, jvp_p, st, tz)
    if (st /= RGDESC_OK) error stop "jvp(+h) failed"
    call tplan%jvp(pos_m, v, jvp_m, st, tz)
    if (st /= RGDESC_OK) error stop "jvp(-h) failed"
    if (size(jvp_p) /= d_len .or. size(jvp_m) /= d_len) error stop "unexpected jvp length"
    if (.not. all(ieee_is_finite(jvp_p)) .or. .not. all(ieee_is_finite(jvp_m))) then
      error stop "non-finite jvp"
    end if
    do idx = 1, d_len
      fd_val = (jvp_p(idx) - jvp_m(idx)) / (2.0_c_double * fd_step)
      if (.not. (abs(d2_uv(idx) - fd_val) <= tol_fd * (1.0_c_double + abs(fd_val)))) then
        print *, "FAIL [", label, "]: D2 FD mismatch at", idx, d2_uv(idx), fd_val
        error stop "D2 central FD check failed"
      end if
    end do

    ! 2. Exact adjoint duality: <u, (D_v J)^T w> == <w, D^2 Phi[u, v]>
    allocate(w_desc(d_len))
    do idx = 1, d_len
      w_desc(idx) = sin(0.37_c_double * real(idx, c_double))
    end do
    call tplan%weighted_hessian_vec(tpos, w_desc, v, hwv, st, tz)
    if (st /= RGDESC_OK) error stop "weighted_hessian_vec failed"
    if (size(hwv) /= nd) error stop "unexpected hwv length"
    if (.not. all(ieee_is_finite(hwv))) error stop "non-finite hwv"

    dual_lhs = dot_product(u, hwv)
    dual_rhs = dot_product(w_desc, d2_uv)
    if (abs(dual_lhs - dual_rhs) > tol_dual * (1.0_c_double + abs(dual_lhs))) then
      print *, "FAIL [", label, "]: 2nd-order adjoint mismatch", dual_lhs, dual_rhs
      error stop "weighted_hessian_vec adjoint duality failed"
    end if

    ! 3. PullbackMetric with parameter-free OAS (damping = 0.0) & translation removal
    call metric%init(tplan, tpos, st, atomic_numbers=tz, &
        remove_translation=.true., damping=0.0_c_double)
    if (st /= RGDESC_OK) error stop "metric%init (OAS) failed"

    eff_lam = metric%eff_damping()
    rho = metric%oas_rho()
    tr_g = metric%trace_gram()
    if (.not. ieee_is_finite(eff_lam) .or. eff_lam <= 0.0_c_double) then
      error stop "invalid OAS eff_damping"
    end if
    if (.not. ieee_is_finite(rho) .or. rho <= 0.0_c_double .or. rho > 1.0_c_double) then
      error stop "invalid OAS rho"
    end if
    if (.not. ieee_is_finite(tr_g) .or. tr_g <= 0.0_c_double) then
      error stop "invalid trace_gram"
    end if
    if (metric%n_dof() /= nd) error stop "metric%n_dof mismatch"
    if (metric%free_dim() /= nd - 3) error stop "metric%free_dim mismatch"

    ! Inner product & norm consistency
    call metric%inner(v, v, ip_vv, st)
    if (st /= RGDESC_OK) error stop "metric%inner failed"
    call metric%norm(v, norm_v, st)
    if (st /= RGDESC_OK) error stop "metric%norm failed"
    if (.not. (ieee_is_finite(norm_v) .and. ieee_is_finite(ip_vv))) then
      error stop "non-finite metric norm/inner"
    end if
    if (.not. (abs(norm_v * norm_v - ip_vv) <= tol_dual * (1.0_c_double + ip_vv))) then
      error stop "metric norm/inner mismatch"
    end if

    ! Riemannian gradient duality: <u, g_R>_G == <u, g>_2
    do idx = 1, nd
      euc_grad(idx) = cos(0.53_c_double * real(idx, c_double))
    end do
    call metric%riemannian_gradient(euc_grad, rgrad, st)
    if (st /= RGDESC_OK) error stop "metric%riemannian_gradient failed"
    call metric%inner(u, rgrad, ip_u_rgrad, st)
    if (st /= RGDESC_OK) error stop "metric%inner(u, rgrad) failed"
    euc_ip = dot_product(u, euc_grad)
    if (abs(ip_u_rgrad - euc_ip) > tol_solve * (1.0_c_double + abs(euc_ip))) then
      error stop "riemannian_gradient duality mismatch"
    end if

    ! Christoffel symmetry & horizontal constraint
    call metric%christoffel(tplan, tpos, u, v, gamma_uv, st, tz)
    if (st /= RGDESC_OK) error stop "metric%christoffel(u, v) failed"
    call metric%christoffel(tplan, tpos, v, u, gamma_vu, st, tz)
    if (st /= RGDESC_OK) error stop "metric%christoffel(v, u) failed"
    call metric%christoffel(tplan, tpos, v, v, gamma_vv, st, tz)
    if (st /= RGDESC_OK) error stop "metric%christoffel(v, v) failed"
    if (.not. all(ieee_is_finite(gamma_uv))) error stop "non-finite gamma_uv"
    do idx = 1, nd
      if (abs(gamma_uv(idx) - gamma_vu(idx)) > tol_dual * (1.0_c_double + abs(gamma_uv(idx)))) then
        error stop "christoffel symmetry mismatch"
      end if
    end do
    do ax = 1, 3
      net_t = sum(gamma_uv(ax:nd:3))
      if (abs(net_t) > tol_solve) error stop "christoffel violates zero translation"
    end do

    ! Geodesic retraction & normal curvature consistency
    call metric%geodesic_retract(tplan, tpos, v, step_retr, kappa_retr, accel_retr, st, tz)
    if (st /= RGDESC_OK) error stop "metric%geodesic_retract failed"
    if (.not. all(ieee_is_finite(step_retr))) error stop "non-finite geodesic step"
    if (.not. ieee_is_finite(kappa_retr) .or. kappa_retr < 0.0_c_double) then
      error stop "invalid geodesic kappa_normal"
    end if
    if (.not. ieee_is_finite(accel_retr)) error stop "non-finite geodesic accel_ratio"
    do idx = 1, nd
      if (abs(step_retr(idx) - (v(idx) - 0.5_c_double * gamma_vv(idx))) > &
          tol_dual * (1.0_c_double + abs(v(idx)))) then
        error stop "geodesic_retract step mismatch"
      end if
    end do

    call metric%normal_curvature(tplan, tpos, v, kappa_nc, radius_nc, accel_nc, st, tz)
    if (st /= RGDESC_OK) error stop "metric%normal_curvature failed"
    if (.not. ieee_is_finite(kappa_nc) .or. kappa_nc < 0.0_c_double) then
      error stop "invalid normal_curvature kappa"
    end if
    if (abs(kappa_retr - kappa_nc) > tol_dual * (1.0_c_double + abs(kappa_nc))) then
      error stop "kappa mismatch between geodesic_retract and normal_curvature"
    end if
    if (abs(accel_retr - accel_nc) > tol_dual * (1.0_c_double + abs(accel_nc))) then
      error stop "accel_ratio mismatch between geodesic_retract and normal_curvature"
    end if
    if (kappa_nc > meps) then
      if (abs(radius_nc - 1.0_c_double / kappa_nc) > &
          tol_dual * (1.0_c_double + abs(radius_nc))) then
        error stop "curvature_radius mismatch"
      end if
    end if

    ! Parallel transport: w_H - Gamma[v_H, w_H]
    call metric%christoffel(tplan, tpos, v, w_tan, gamma_vw, st, tz)
    if (st /= RGDESC_OK) error stop "metric%christoffel(v, w) failed"
    call metric%parallel_transport(tplan, tpos, v, w_tan, pt_vec, st, tz)
    if (st /= RGDESC_OK) error stop "metric%parallel_transport failed"
    if (.not. all(ieee_is_finite(pt_vec))) error stop "non-finite parallel_transport"
    do idx = 1, nd
      if (abs(pt_vec(idx) - (w_tan(idx) - gamma_vw(idx))) > &
          tol_dual * (1.0_c_double + abs(w_tan(idx)))) then
        error stop "parallel_transport mismatch"
      end if
    end do

    ! Riemannian HVP self-adjointness: <u, Hess_G E[v]>_G == <v, Hess_G E[u]>_G
    hu = 0.0_c_double
    hv = 0.0_c_double
    do idx = 1, nd
      do jdx = 1, nd
        a_ij = 0.25_c_double * cos(0.43_c_double * real(idx * jdx, c_double))
        if (idx == jdx) a_ij = a_ij + 2.0_c_double
        hu(idx) = hu(idx) + a_ij * u(jdx)
        hv(idx) = hv(idx) + a_ij * v(jdx)
      end do
    end do
    call metric%riemannian_hvp(tplan, tpos, euc_grad, hu, u, rhvp_u, st, tz)
    if (st /= RGDESC_OK) error stop "metric%riemannian_hvp(u) failed"
    call metric%riemannian_hvp(tplan, tpos, euc_grad, hv, v, rhvp_v, st, tz)
    if (st /= RGDESC_OK) error stop "metric%riemannian_hvp(v) failed"
    if (.not. all(ieee_is_finite(rhvp_u)) .or. .not. all(ieee_is_finite(rhvp_v))) then
      error stop "non-finite riemannian_hvp"
    end if
    call metric%inner(u, rhvp_v, sym_lhs, st)
    if (st /= RGDESC_OK) error stop "metric%inner(u, rhvp_v) failed"
    call metric%inner(v, rhvp_u, sym_rhs, st)
    if (st /= RGDESC_OK) error stop "metric%inner(v, rhvp_u) failed"
    if (abs(sym_lhs - sym_rhs) > tol_solve * (1.0_c_double + abs(sym_lhs))) then
      print *, "FAIL [", label, "]: riemannian_hvp symmetry", sym_lhs, sym_rhs
      error stop "riemannian_hvp self-adjointness failed"
    end if

    ! Sectional curvature: K = R / area_sq & 2-plane basis invariance
    call metric%sectional_curvature(tplan, tpos, u, v, k1, r1, a1, st, tz)
    if (st /= RGDESC_OK) error stop "metric%sectional_curvature(u, v) failed"
    if (.not. (ieee_is_finite(k1) .and. ieee_is_finite(r1) .and. ieee_is_finite(a1))) then
      error stop "non-finite sectional_curvature"
    end if
    if (a1 <= 0.0_c_double) error stop "non-positive sectional area_sq"
    if (abs(k1 - r1 / a1) > tol_dual * (1.0_c_double + abs(k1))) then
      error stop "sectional curvature K != R / area_sq"
    end if

    u2 = u + 0.6_c_double * v
    v2 = -0.4_c_double * u + 1.3_c_double * v
    call metric%sectional_curvature(tplan, tpos, u2, v2, k2, r2, a2, st, tz)
    if (st /= RGDESC_OK) error stop "metric%sectional_curvature(u2, v2) failed"
    if (.not. (ieee_is_finite(k2) .and. ieee_is_finite(r2) .and. a2 > 0.0_c_double)) then
      error stop "invalid transformed sectional_curvature"
    end if
    if (.not. (abs(k1 - k2) <= tol_solve * (1.0_c_double + abs(k1)))) then
      error stop "sectional curvature not 2-plane basis invariant"
    end if

    ! Collinear tangent vectors fail cleanly with RGDESC_ERR_INVALID_GEOMETRY
    call metric%sectional_curvature(tplan, tpos, u, u, k2, r2, a2, st, tz)
    if (st /= RGDESC_ERR_INVALID_GEOMETRY) then
      error stop "expected RGDESC_ERR_INVALID_GEOMETRY for collinear sectional_curvature"
    end if

    ! Curvature-adaptive geodesic retraction: unclipped, clipped, zero velocity
    v_zero = 0.0_c_double
    u_twice = 2.0_c_double * u
    oas_flat = (rho >= 1.0_c_double - tol_dual)
    rate = max(kappa_nc * norm_v, 0.5_c_double * accel_nc)
    if (oas_flat) then
      if (.not. (rate <= tol_solve)) error stop "flat OAS curvature rate not zero"
      call metric%curvature_adaptive_retract(tplan, tpos, v, step_adap, &
          step_scale, adap_clipped, kappa_adap, radius_adap, st, tz)
      if (st /= RGDESC_OK) error stop "curvature_adaptive_retract (flat OAS) failed"
      if (.not. (abs(step_scale - 1.0_c_double) <= tol_dual) .or. adap_clipped) then
        error stop "flat OAS adaptive step should be unclipped"
      end if
      if (.not. (abs(kappa_adap) <= tol_solve)) error stop "flat OAS kappa_normal must be 0"
      if (ieee_is_finite(radius_adap) .or. ieee_is_nan(radius_adap) .or. &
          radius_adap <= 0.0_c_double) then
        error stop "flat OAS curvature_radius must be +Inf"
      end if
      if (size(step_adap) /= nd .or. .not. all(ieee_is_finite(step_adap))) then
        error stop "invalid flat OAS adaptive step"
      end if
      do idx = 1, nd
        if (.not. (abs(step_adap(idx) - v(idx)) <= tol_solve * (1.0_c_double + abs(v(idx))))) then
          error stop "flat OAS adaptive step != v"
        end if
      end do

      call metric_curv%init(tplan, tpos, st, atomic_numbers=tz, &
          remove_translation=.true., damping=0.25_c_double)
      if (st /= RGDESC_OK) error stop "metric_curv%init failed"
      adap_metric => metric_curv
      call adap_metric%norm(v, adap_norm_v, st)
      if (st /= RGDESC_OK) error stop "metric_curv%norm failed"
      call adap_metric%normal_curvature(tplan, tpos, v, adap_kappa_nc, adap_radius_nc, &
          adap_accel_nc, st, tz)
      if (st /= RGDESC_OK) error stop "metric_curv%normal_curvature failed"
      call adap_metric%christoffel(tplan, tpos, v, v, adap_gamma_vv, st, tz)
      if (st /= RGDESC_OK) error stop "metric_curv%christoffel failed"
      rate = max(adap_kappa_nc * adap_norm_v, 0.5_c_double * adap_accel_nc)
    else
      adap_metric => metric
      adap_norm_v = norm_v
      adap_kappa_nc = kappa_nc
      adap_accel_nc = accel_nc
      call move_alloc(gamma_vv, adap_gamma_vv)
    end if
    if (.not. allocated(adap_gamma_vv)) error stop "missing adaptive Christoffel vector"
    if (size(adap_gamma_vv) /= nd) error stop "invalid adaptive Christoffel dimension"

    if (.not. (ieee_is_finite(rate) .and. rate > meps)) error stop "curvature rate not positive"
    s_small = 0.25_c_double / (1.0_c_double + rate)
    s_large = 4.0_c_double / rate
    v_small = s_small * v
    v_large = s_large * v

    call adap_metric%curvature_adaptive_retract(tplan, tpos, v_small, step_adap, &
        step_scale, adap_clipped, kappa_adap, radius_adap, st, tz)
    if (st /= RGDESC_OK) error stop "curvature_adaptive_retract (small) failed"
    if (.not. (abs(step_scale - 1.0_c_double) <= tol_dual) .or. adap_clipped) then
      error stop "small adaptive step should be unclipped"
    end if
    if (.not. (abs(kappa_adap - adap_kappa_nc) <= tol_dual * (1.0_c_double + adap_kappa_nc))) then
      error stop "small adaptive kappa_normal mismatch"
    end if
    if (size(step_adap) /= nd .or. .not. all(ieee_is_finite(step_adap))) then
      error stop "invalid small adaptive step"
    end if
    do idx = 1, nd
      lin_term = s_small * v(idx)
      quad_term = 0.5_c_double * s_small * s_small * adap_gamma_vv(idx)
      expected_step = lin_term - quad_term
      if (.not. (abs(step_adap(idx) - expected_step) <= &
          tol_solve * (1.0_c_double + abs(lin_term) + abs(quad_term)))) then
        error stop "small adaptive step formula mismatch"
      end if
    end do

    call adap_metric%curvature_adaptive_retract(tplan, tpos, v_large, step_adap, &
        step_scale, adap_clipped, kappa_adap, radius_adap, st, tz)
    if (st /= RGDESC_OK) error stop "curvature_adaptive_retract (large) failed"
    if (.not. adap_clipped) error stop "large adaptive step must be clipped"
    if (.not. (step_scale > 0.0_c_double .and. step_scale < 1.0_c_double)) then
      error stop "large adaptive step_scale out of (0, 1)"
    end if
    if (.not. (abs(step_scale - 0.25_c_double) <= tol_solve)) then
      error stop "large adaptive step_scale mismatch"
    end if
    eff_scale = step_scale * s_large
    if (.not. (kappa_adap * eff_scale * adap_norm_v <= 1.0_c_double + tol_solve)) then
      error stop "large adaptive normal deflection exceeded 1"
    end if
    if (kappa_adap > meps) then
      if (.not. (abs(radius_adap - 1.0_c_double / kappa_adap) <= &
          tol_dual * (1.0_c_double + abs(radius_adap)))) then
        error stop "large adaptive curvature_radius mismatch"
      end if
    end if
    if (size(step_adap) /= nd .or. .not. all(ieee_is_finite(step_adap))) then
      error stop "invalid large adaptive step"
    end if
    do idx = 1, nd
      lin_term = eff_scale * v(idx)
      quad_term = 0.5_c_double * eff_scale * eff_scale * adap_gamma_vv(idx)
      expected_step = lin_term - quad_term
      if (.not. (abs(step_adap(idx) - expected_step) <= &
          tol_solve * (1.0_c_double + abs(lin_term) + abs(quad_term)))) then
        error stop "large adaptive step formula mismatch"
      end if
    end do

    call adap_metric%curvature_adaptive_retract(tplan, tpos, v_zero, step_adap, &
        step_scale, adap_clipped, kappa_adap, radius_adap, st, tz)
    if (st /= RGDESC_OK) error stop "curvature_adaptive_retract (zero) failed"
    if (abs(step_scale - 1.0_c_double) > tol_dual .or. adap_clipped) then
      error stop "zero adaptive step should be unclipped"
    end if
    if (abs(kappa_adap) > tol_dual) error stop "zero adaptive kappa_normal must be 0"
    if (ieee_is_finite(radius_adap) .or. ieee_is_nan(radius_adap)) then
      error stop "zero adaptive curvature_radius must be +Inf"
    end if
    if (radius_adap <= 0.0_c_double) error stop "zero adaptive curvature_radius not positive"
    if (any(abs(step_adap) > tol_dual)) error stop "zero adaptive step must be 0"
    if (oas_flat) call metric_curv%destroy()

    ! Intrinsic Ricci curvature: ratio, quadratic scaling, zero tangent
    call metric%inner(u, u, ip_uu, st)
    if (st /= RGDESC_OK .or. ip_uu <= 0.0_c_double) error stop "metric%inner(u, u) failed"
    call metric%ricci_curvature(tplan, tpos, u, ric_uu, norm_ric, h_norm_ric, st, tz)
    if (st /= RGDESC_OK) error stop "metric%ricci_curvature(u) failed"
    if (.not. (ieee_is_finite(ric_uu) .and. ieee_is_finite(norm_ric) .and. &
        ieee_is_finite(h_norm_ric))) then
      error stop "non-finite ricci_curvature"
    end if
    if (h_norm_ric < 0.0_c_double) error stop "negative ricci mean_curvature_norm"
    if (abs(norm_ric - ric_uu / ip_uu) > tol_solve * (1.0_c_double + abs(norm_ric))) then
      error stop "normalized_ricci mismatch"
    end if

    call metric%ricci_curvature(tplan, tpos, u_twice, ric_2u, norm_ric_2u, &
        h_norm_tmp, st, tz)
    if (st /= RGDESC_OK) error stop "metric%ricci_curvature(2u) failed"
    if (abs(ric_2u - 4.0_c_double * ric_uu) > tol_solve * (1.0_c_double + abs(ric_2u))) then
      error stop "ricci quadratic scaling mismatch"
    end if
    if (abs(norm_ric_2u - norm_ric) > tol_solve * (1.0_c_double + abs(norm_ric))) then
      error stop "normalized_ricci scale invariance mismatch"
    end if
    if (abs(h_norm_tmp - h_norm_ric) > tol_solve * (1.0_c_double + h_norm_ric)) then
      error stop "ricci mean_curvature_norm mismatch on 2u"
    end if

    call metric%ricci_curvature(tplan, tpos, v_zero, ric_zero, norm_ric_zero, &
        h_norm_tmp, st, tz)
    if (st /= RGDESC_OK) error stop "metric%ricci_curvature(0) failed"
    if (abs(ric_zero) > tol_dual .or. abs(norm_ric_zero) > tol_dual) then
      error stop "ricci(0) must be 0"
    end if

    ! Intrinsic scalar curvature: Gauss identity, mean curvature parity, mean K
    call metric%scalar_curvature(tplan, tpos, scal_s, h_norm_sc, frob_sq, &
        mean_k, st, tz)
    if (st /= RGDESC_OK) error stop "metric%scalar_curvature failed"
    if (.not. (ieee_is_finite(scal_s) .and. ieee_is_finite(h_norm_sc) .and. &
        ieee_is_finite(frob_sq) .and. ieee_is_finite(mean_k))) then
      error stop "non-finite scalar_curvature"
    end if
    if (h_norm_sc < 0.0_c_double .or. frob_sq < 0.0_c_double) then
      error stop "negative scalar_curvature norm/frobenius"
    end if
    if (abs(h_norm_ric - h_norm_sc) > tol_solve * (1.0_c_double + h_norm_sc)) then
      error stop "ricci/scalar mean_curvature_norm mismatch"
    end if
    if (abs((h_norm_sc * h_norm_sc - frob_sq) - scal_s) > &
        tol_solve * (1.0_c_double + abs(scal_s) + frob_sq)) then
      error stop "Gauss scalar curvature identity failed"
    end if
    k_free = metric%free_dim()
    if (k_free < 2) error stop "expected k_free >= 2"
    expected_mean_k = scal_s / real(k_free * (k_free - 1), c_double)
    if (abs(mean_k - expected_mean_k) > tol_dual * (1.0_c_double + abs(mean_k))) then
      error stop "mean_sectional_curvature mismatch"
    end if

    ! Explicit fixed damping, weights, and frozen coordinate check
    allocate(custom_w(d_len))
    custom_w = 1.5_c_double
    frozen = 0_c_int8_t
    frozen(3) = 1_c_int8_t
    call metric_fixed%init(tplan, tpos, st, atomic_numbers=tz, &
        remove_translation=.false., damping=0.25_c_double, &
        weights=custom_w, frozen_mask=frozen)
    if (st /= RGDESC_OK) error stop "metric_fixed%init failed"
    if (abs(metric_fixed%eff_damping() - 0.25_c_double) > tol_dual) then
      error stop "explicit eff_damping mismatch"
    end if
    if (.not. ieee_is_nan(metric_fixed%oas_rho())) then
      error stop "expected NaN oas_rho for explicit damping"
    end if
    if (metric_fixed%free_dim() /= nd - 1) error stop "metric_fixed%free_dim mismatch"
    call metric_fixed%christoffel(tplan, tpos, u, v, gamma_f, st, tz)
    if (st /= RGDESC_OK) error stop "metric_fixed%christoffel failed"
    if (.not. ieee_is_finite(gamma_f(3)) .or. abs(gamma_f(3)) > 0.0_c_double) then
      error stop "frozen coordinate not zeroed in christoffel"
    end if
    call metric_fixed%destroy()

    call metric%destroy()
    call metric%destroy()
    deallocate(custom_w)
    deallocate(w_desc)
  end subroutine verify_second_order_and_metric

end program test_rgdesc
