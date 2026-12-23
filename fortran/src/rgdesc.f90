!> Modern Fortran OOP wrapper around `rgdesc_ffi` with automatic finalization
!> and Fortran column-major <-> C row-major array handling.
module rgdesc
  use, intrinsic :: iso_c_binding
  use rgdesc_ffi
  implicit none
  private

  public :: rgdesc_plan, rgdesc_pullback_metric
  public :: rgdesc_soap_config_t, rgdesc_ace_config_t, rgdesc_pair_config_t
  public :: rgdesc_steinhardt_config_t
  public :: rgdesc_pullback_config_t, rgdesc_version_t
  public :: RGDESC_OK, RGDESC_ERR_NULL, RGDESC_ERR_INVALID_CONFIG
  public :: RGDESC_ERR_INVALID_GEOMETRY, RGDESC_ERR_DIM_MISMATCH
  public :: RGDESC_ERR_ABI_MISMATCH, RGDESC_ERR_SOLVER, RGDESC_ERR_PANIC
  public :: RGDESC_CELL_FREE, RGDESC_CELL_ORTHO, RGDESC_CELL_TRICLINIC
  public :: RGDESC_SMOOTHING_SHIFTED_COSINE, RGDESC_SMOOTHING_POLYNOMIAL_C2
  public :: RGDESC_SMOOTHING_NONE
  public :: RGDESC_RADIAL_GTO, RGDESC_RADIAL_CHEBYSHEV, RGDESC_RADIAL_SPHERICAL_BESSEL
  public :: RGDESC_AGG_PER_ATOM, RGDESC_AGG_SYSTEM_MEAN, RGDESC_AGG_SYSTEM_SUM
  public :: RGDESC_AGG_SPECIES_MEAN, RGDESC_AGG_SPECIES_LEFTOVER
  public :: RGDESC_NORM_NONE, RGDESC_NORM_L2_UNIT, RGDESC_NORM_CONTRACTIVE_L2
  public :: rgdesc_abi_version, rgdesc_solve_pullback

  !> Managed descriptor plan handle with deterministic `final` cleanup.
  type :: rgdesc_plan
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    procedure :: init_soap => plan_init_soap
    procedure :: init_ace => plan_init_ace
    procedure :: init_invdist => plan_init_invdist
    procedure :: init_morse => plan_init_morse
    procedure :: init_steinhardt => plan_init_steinhardt
    procedure :: dim => plan_dim
    procedure :: eval => plan_eval
    procedure :: eval_jacobian => plan_eval_jacobian
    procedure :: jvp => plan_jvp
    procedure :: vjp => plan_vjp
    procedure :: supports_second_order => plan_supports_second_order
    procedure :: directional_second_derivative => plan_directional_second_derivative
    procedure :: weighted_hessian_vec => plan_weighted_hessian_vec
    procedure :: destroy => plan_destroy
    final :: plan_finalize
  end type rgdesc_plan

  !> Managed pre-factored constrained Riemannian pullback metric handle with
  !> deterministic `final` cleanup.
  type :: rgdesc_pullback_metric
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    procedure :: init => metric_init
    procedure :: destroy => metric_destroy
    procedure :: eff_damping => metric_eff_damping
    procedure :: oas_rho => metric_oas_rho
    procedure :: trace_gram => metric_trace_gram
    procedure :: free_dim => metric_free_dim
    procedure :: n_dof => metric_n_dof
    procedure :: inner => metric_inner
    procedure :: norm => metric_norm
    procedure :: riemannian_gradient => metric_riemannian_gradient
    procedure :: christoffel => metric_christoffel
    procedure :: geodesic_retract => metric_geodesic_retract
    procedure :: curvature_adaptive_retract => metric_curvature_adaptive_retract
    procedure :: parallel_transport => metric_parallel_transport
    procedure :: riemannian_hvp => metric_riemannian_hvp
    procedure :: normal_curvature => metric_normal_curvature
    procedure :: sectional_curvature => metric_sectional_curvature
    procedure :: ricci_curvature => metric_ricci_curvature
    procedure :: scalar_curvature => metric_scalar_curvature
    final :: metric_finalize
  end type rgdesc_pullback_metric

contains

  subroutine plan_destroy(self)
    class(rgdesc_plan), intent(inout) :: self
    if (c_associated(self%handle)) then
      call rgdesc_plan_destroy(self%handle)
      self%handle = c_null_ptr
    end if
  end subroutine plan_destroy

  subroutine plan_finalize(self)
    type(rgdesc_plan), intent(inout) :: self
    call self%destroy()
  end subroutine plan_finalize

  subroutine plan_init_soap(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_soap_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_soap(cfg, self%handle)
  end subroutine plan_init_soap

  subroutine plan_init_ace(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_ace_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_ace(cfg, self%handle)
  end subroutine plan_init_ace

  subroutine plan_init_invdist(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_pair_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_invdist(cfg, self%handle)
  end subroutine plan_init_invdist

  subroutine plan_init_morse(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_pair_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_morse(cfg, self%handle)
  end subroutine plan_init_morse

  subroutine plan_init_steinhardt(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_steinhardt_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_steinhardt(cfg, self%handle)
  end subroutine plan_init_steinhardt

  !> C view of `positions(3, n_atoms)` and of one species per atom, for calls made
  !> by the procedure that asks for it. An empty `atomic_numbers` means no species.
  !>
  !> The C library reads both arrays through their first address and assumes that
  !> they have no gaps. `contiguous` in this procedure and in every procedure that
  !> calls it makes the compiler hand over a section with a stride as a packed
  !> copy, which lives until the outermost of them returns.
  subroutine make_sys(positions, sys, status, atomic_numbers)
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    type(rgdesc_system_t), intent(out) :: sys
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)

    status = RGDESC_ERR_DIM_MISMATCH
    if (size(positions, 1) /= 3) return
    sys%n_atoms = size(positions, 2, kind=c_size_t)
    if (sys%n_atoms > 0) sys%positions = c_loc(positions(1, 1))
    if (present(atomic_numbers)) then
      if (size(atomic_numbers) > 0) then
        if (size(atomic_numbers, kind=c_size_t) /= sys%n_atoms) return
        sys%atomic_numbers = c_loc(atomic_numbers(1))
      end if
    end if
    status = RGDESC_OK
  end subroutine make_sys

  !> Number of features for this system, 0 when `status` reports an error.
  function plan_dim(self, positions, n_atoms, atomic_numbers, status) result(d)
    class(rgdesc_plan), intent(in) :: self
    integer, intent(in) :: n_atoms
    real(c_double), intent(in), target :: positions(3, n_atoms)
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(n_atoms)
    integer(c_int), intent(out) :: status
    integer :: d
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: c_dim

    d = 0
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    status = rgdesc_plan_dim(self%handle, sys, c_dim)
    if (status == RGDESC_OK) d = int(c_dim)
  end function plan_dim

  !> Evaluate the descriptor for `positions(3, n_atoms)`, whose column-major order
  !> is the order `[x0, y0, z0, x1, y1, z1, ...]` of the C library.
  subroutine plan_eval(self, positions, desc, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), allocatable, intent(out) :: desc(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d

    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    status = rgdesc_plan_dim(self%handle, sys, d)
    if (status /= RGDESC_OK) return
    allocate(desc(int(d)))
    status = rgdesc_eval(self%handle, sys, desc, d)
  end subroutine plan_eval

  !> Evaluate descriptor and Jacobian. Returned `jac(3*n_atoms, D)` stores column `r`
  !> as the Cartesian gradient of feature `r`, matching C row-major `[D, 3*n_atoms]`
  !> with zero transpose copy.
  subroutine plan_eval_jacobian(self, positions, desc, jac_t, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), allocatable, intent(out) :: desc(:)
    real(c_double), allocatable, intent(out) :: jac_t(:, :)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d, n_dof

    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    n_dof = 3_c_size_t * sys%n_atoms
    status = rgdesc_plan_dim(self%handle, sys, d)
    if (status /= RGDESC_OK) return
    allocate(desc(int(d)))
    allocate(jac_t(int(n_dof), int(d)))
    status = rgdesc_eval_jacobian(self%handle, sys, desc, d, jac_t, d * n_dof)
  end subroutine plan_eval_jacobian

  subroutine plan_jvp(self, positions, v_cart, out_jvp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: v_cart(:)
    real(c_double), allocatable, intent(out) :: out_jvp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d

    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    status = rgdesc_plan_dim(self%handle, sys, d)
    if (status /= RGDESC_OK) return
    allocate(out_jvp(int(d)))
    status = rgdesc_jvp(self%handle, sys, v_cart, int(size(v_cart), c_size_t), out_jvp, d)
  end subroutine plan_jvp

  subroutine plan_vjp(self, positions, u_desc, out_vjp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: u_desc(:)
    real(c_double), allocatable, intent(out) :: out_vjp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: n_dof

    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    n_dof = 3_c_size_t * sys%n_atoms
    allocate(out_vjp(int(n_dof)))
    status = rgdesc_vjp(self%handle, sys, u_desc, int(size(u_desc), c_size_t), out_vjp, n_dof)
  end subroutine plan_vjp

  function plan_supports_second_order(self) result(supported)
    class(rgdesc_plan), intent(in) :: self
    logical :: supported
    supported = (rgdesc_supports_second_order(self%handle) /= 0_c_int)
  end function plan_supports_second_order

  subroutine plan_directional_second_derivative(self, positions, u, v, out_d2, &
      status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: out_d2(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d, n_dof

    if (size(u) /= size(v)) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    n_dof = size(u, kind=c_size_t)
    status = rgdesc_plan_dim(self%handle, sys, d)
    if (status /= RGDESC_OK) return
    allocate(out_d2(int(d)))
    status = rgdesc_directional_second_derivative( &
        self%handle, sys, u, v, n_dof, out_d2, d)
  end subroutine plan_directional_second_derivative

  subroutine plan_weighted_hessian_vec(self, positions, w, v, out_hvp, &
      status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: w(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: out_hvp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: n_dof

    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    n_dof = 3_c_size_t * sys%n_atoms
    allocate(out_hvp(int(n_dof)))
    status = rgdesc_weighted_hessian_vec( &
        self%handle, sys, w, int(size(w), c_size_t), &
        v, int(size(v), c_size_t), out_hvp, n_dof)
  end subroutine plan_weighted_hessian_vec

  subroutine metric_destroy(self)
    class(rgdesc_pullback_metric), intent(inout) :: self
    if (c_associated(self%handle)) then
      call rgdesc_pullback_metric_free(self%handle)
      self%handle = c_null_ptr
    end if
  end subroutine metric_destroy

  subroutine metric_finalize(self)
    type(rgdesc_pullback_metric), intent(inout) :: self
    call self%destroy()
  end subroutine metric_finalize

  subroutine metric_init(self, plan, positions, status, atomic_numbers, &
      remove_translation, damping, weights, frozen_mask)
    class(rgdesc_pullback_metric), intent(inout) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    logical, intent(in), optional :: remove_translation
    real(c_double), intent(in), optional :: damping
    real(c_double), intent(in), target, contiguous, optional :: weights(:)
    integer(c_int8_t), intent(in), target, contiguous, optional :: frozen_mask(:)
    type(rgdesc_system_t) :: sys
    type(c_ptr) :: c_weights, c_frozen
    integer(c_size_t) :: c_weights_len, c_n_dof
    integer(c_int8_t) :: c_remove_trans
    real(c_double) :: c_damping

    call self%destroy()
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return

    c_weights = c_null_ptr
    c_weights_len = 0_c_size_t
    if (present(weights)) then
      if (size(weights) > 0) then
        c_weights = c_loc(weights(1))
        c_weights_len = int(size(weights), c_size_t)
      end if
    end if

    c_frozen = c_null_ptr
    c_n_dof = 0_c_size_t
    if (present(frozen_mask)) then
      if (size(frozen_mask) > 0) then
        c_frozen = c_loc(frozen_mask(1))
        c_n_dof = int(size(frozen_mask), c_size_t)
      end if
    end if

    c_remove_trans = 0_c_int8_t
    if (present(remove_translation)) then
      if (remove_translation) c_remove_trans = 1_c_int8_t
    end if

    c_damping = 0.0_c_double
    if (present(damping)) c_damping = damping

    self%handle = rgdesc_pullback_metric_create( &
        plan%handle, sys, c_weights, c_weights_len, c_frozen, c_n_dof, &
        c_remove_trans, c_damping, status)
  end subroutine metric_init

  function metric_eff_damping(self) result(val)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double) :: val
    val = rgdesc_pullback_metric_eff_damping(self%handle)
  end function metric_eff_damping

  function metric_oas_rho(self) result(val)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double) :: val
    val = rgdesc_pullback_metric_oas_rho(self%handle)
  end function metric_oas_rho

  function metric_trace_gram(self) result(val)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double) :: val
    val = rgdesc_pullback_metric_trace_gram(self%handle)
  end function metric_trace_gram

  function metric_free_dim(self) result(k)
    class(rgdesc_pullback_metric), intent(in) :: self
    integer :: k
    k = int(rgdesc_pullback_metric_free_dim(self%handle))
  end function metric_free_dim

  function metric_n_dof(self) result(n)
    class(rgdesc_pullback_metric), intent(in) :: self
    integer :: n
    n = int(rgdesc_pullback_metric_n_dof(self%handle))
  end function metric_n_dof

  subroutine metric_inner(self, u, v, val, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: val
    integer(c_int), intent(out) :: status

    val = 0.0_c_double
    if (size(u) /= size(v)) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    status = rgdesc_pullback_metric_inner( &
        self%handle, u, v, int(size(u), c_size_t), val)
  end subroutine metric_inner

  subroutine metric_norm(self, v, val, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: val
    integer(c_int), intent(out) :: status

    val = 0.0_c_double
    status = rgdesc_pullback_metric_norm( &
        self%handle, v, int(size(v), c_size_t), val)
  end subroutine metric_norm

  subroutine metric_riemannian_gradient(self, euc_grad, rgrad, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double), intent(in) :: euc_grad(:)
    real(c_double), allocatable, intent(out) :: rgrad(:)
    integer(c_int), intent(out) :: status
    integer(c_size_t) :: n_dof

    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(euc_grad), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    allocate(rgrad(int(n_dof)))
    status = rgdesc_pullback_metric_riemannian_gradient( &
        self%handle, euc_grad, n_dof, rgrad)
  end subroutine metric_riemannian_gradient

  subroutine metric_christoffel(self, plan, positions, u, v, gamma_out, &
      status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: gamma_out(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: n_dof

    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(u), c_size_t) /= n_dof .or. int(size(v), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    allocate(gamma_out(int(n_dof)))
    status = rgdesc_pullback_metric_christoffel( &
        self%handle, plan%handle, sys, u, v, n_dof, gamma_out)
  end subroutine metric_christoffel

  subroutine metric_geodesic_retract(self, plan, positions, v, step_out, &
      kappa_normal, accel_ratio, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: step_out(:)
    real(c_double), intent(out) :: kappa_normal
    real(c_double), intent(out) :: accel_ratio
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    real(c_double), target :: c_kappa, c_accel
    integer(c_size_t) :: n_dof

    kappa_normal = 0.0_c_double
    accel_ratio = 0.0_c_double
    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(v), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    allocate(step_out(int(n_dof)))
    c_kappa = 0.0_c_double
    c_accel = 0.0_c_double
    status = rgdesc_pullback_metric_geodesic_retract( &
        self%handle, plan%handle, sys, v, n_dof, step_out, &
        c_loc(c_kappa), c_loc(c_accel))
    kappa_normal = c_kappa
    accel_ratio = c_accel
  end subroutine metric_geodesic_retract

  subroutine metric_parallel_transport(self, plan, positions, v, w, out_vec, &
      status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(in) :: w(:)
    real(c_double), allocatable, intent(out) :: out_vec(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: n_dof

    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(v), c_size_t) /= n_dof .or. int(size(w), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    allocate(out_vec(int(n_dof)))
    status = rgdesc_pullback_metric_parallel_transport( &
        self%handle, plan%handle, sys, v, w, n_dof, out_vec)
  end subroutine metric_parallel_transport

  subroutine metric_riemannian_hvp(self, plan, positions, euc_grad, euc_hvp, &
      v, rhvp_out, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: euc_grad(:)
    real(c_double), intent(in) :: euc_hvp(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: rhvp_out(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: n_dof

    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(euc_grad), c_size_t) /= n_dof .or. &
        int(size(euc_hvp), c_size_t) /= n_dof .or. &
        int(size(v), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    allocate(rhvp_out(int(n_dof)))
    status = rgdesc_pullback_metric_riemannian_hvp( &
        self%handle, plan%handle, sys, euc_grad, euc_hvp, v, n_dof, rhvp_out)
  end subroutine metric_riemannian_hvp

  subroutine metric_normal_curvature(self, plan, positions, v, kappa_normal, &
      curvature_radius, accel_ratio, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: kappa_normal
    real(c_double), intent(out) :: curvature_radius
    real(c_double), intent(out) :: accel_ratio
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    real(c_double), target :: c_kappa, c_radius, c_accel
    integer(c_size_t) :: n_dof

    kappa_normal = 0.0_c_double
    curvature_radius = 0.0_c_double
    accel_ratio = 0.0_c_double
    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(v), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    c_kappa = 0.0_c_double
    c_radius = 0.0_c_double
    c_accel = 0.0_c_double
    status = rgdesc_pullback_metric_normal_curvature( &
        self%handle, plan%handle, sys, v, n_dof, &
        c_loc(c_kappa), c_loc(c_radius), c_loc(c_accel))
    kappa_normal = c_kappa
    curvature_radius = c_radius
    accel_ratio = c_accel
  end subroutine metric_normal_curvature

  subroutine metric_sectional_curvature(self, plan, positions, u, v, k_out, &
      riemann_out, area_sq_out, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: k_out
    real(c_double), intent(out) :: riemann_out
    real(c_double), intent(out) :: area_sq_out
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    real(c_double), target :: c_k, c_riemann, c_area_sq
    integer(c_size_t) :: n_dof

    k_out = 0.0_c_double
    riemann_out = 0.0_c_double
    area_sq_out = 0.0_c_double
    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(u), c_size_t) /= n_dof .or. int(size(v), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    c_k = 0.0_c_double
    c_riemann = 0.0_c_double
    c_area_sq = 0.0_c_double
    status = rgdesc_pullback_metric_sectional_curvature( &
        self%handle, plan%handle, sys, u, v, n_dof, &
        c_loc(c_k), c_loc(c_riemann), c_loc(c_area_sq))
    k_out = c_k
    riemann_out = c_riemann
    area_sq_out = c_area_sq
  end subroutine metric_sectional_curvature

  subroutine metric_curvature_adaptive_retract(self, plan, positions, v, &
      step_out, step_scale, clipped, kappa_normal, curvature_radius, &
      status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: step_out(:)
    real(c_double), intent(out) :: step_scale
    logical, intent(out) :: clipped
    real(c_double), intent(out) :: kappa_normal
    real(c_double), intent(out) :: curvature_radius
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    real(c_double), target :: c_scale, c_kappa, c_radius
    integer(c_int8_t), target :: c_clipped
    integer(c_size_t) :: n_dof

    step_scale = 1.0_c_double
    clipped = .false.
    kappa_normal = 0.0_c_double
    curvature_radius = 0.0_c_double
    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(v), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    allocate(step_out(int(n_dof)))
    c_scale = 1.0_c_double
    c_clipped = 0_c_int8_t
    c_kappa = 0.0_c_double
    c_radius = 0.0_c_double
    status = rgdesc_pullback_metric_curvature_adaptive_retract( &
        self%handle, plan%handle, sys, v, n_dof, step_out, &
        c_loc(c_scale), c_loc(c_clipped), c_loc(c_kappa), c_loc(c_radius))
    step_scale = c_scale
    clipped = (c_clipped /= 0_c_int8_t)
    kappa_normal = c_kappa
    curvature_radius = c_radius
  end subroutine metric_curvature_adaptive_retract

  subroutine metric_ricci_curvature(self, plan, positions, u, ricci_uu, &
      normalized_ricci, mean_curvature_norm, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(out) :: ricci_uu
    real(c_double), intent(out) :: normalized_ricci
    real(c_double), intent(out) :: mean_curvature_norm
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    real(c_double), target :: c_ricci, c_norm_ricci, c_h_norm
    integer(c_size_t) :: n_dof

    ricci_uu = 0.0_c_double
    normalized_ricci = 0.0_c_double
    mean_curvature_norm = 0.0_c_double
    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    n_dof = rgdesc_pullback_metric_n_dof(self%handle)
    if (int(size(u), c_size_t) /= n_dof) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    c_ricci = 0.0_c_double
    c_norm_ricci = 0.0_c_double
    c_h_norm = 0.0_c_double
    status = rgdesc_pullback_metric_ricci_curvature( &
        self%handle, plan%handle, sys, u, n_dof, &
        c_loc(c_ricci), c_loc(c_norm_ricci), c_loc(c_h_norm))
    ricci_uu = c_ricci
    normalized_ricci = c_norm_ricci
    mean_curvature_norm = c_h_norm
  end subroutine metric_ricci_curvature

  subroutine metric_scalar_curvature(self, plan, positions, &
      scalar_curvature, mean_curvature_norm, frobenius_ii_sq, &
      mean_sectional_curvature, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in), target, contiguous :: positions(:, :)
    real(c_double), intent(out) :: scalar_curvature
    real(c_double), intent(out) :: mean_curvature_norm
    real(c_double), intent(out) :: frobenius_ii_sq
    real(c_double), intent(out) :: mean_sectional_curvature
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, contiguous, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    real(c_double), target :: c_scal, c_h_norm, c_frob_sq, c_mean_k

    scalar_curvature = 0.0_c_double
    mean_curvature_norm = 0.0_c_double
    frobenius_ii_sq = 0.0_c_double
    mean_sectional_curvature = 0.0_c_double
    if (.not. c_associated(self%handle)) then
      status = RGDESC_ERR_NULL
      return
    end if
    call make_sys(positions, sys, status, atomic_numbers)
    if (status /= RGDESC_OK) return
    c_scal = 0.0_c_double
    c_h_norm = 0.0_c_double
    c_frob_sq = 0.0_c_double
    c_mean_k = 0.0_c_double
    status = rgdesc_pullback_metric_scalar_curvature( &
        self%handle, plan%handle, sys, &
        c_loc(c_scal), c_loc(c_h_norm), c_loc(c_frob_sq), c_loc(c_mean_k))
    scalar_curvature = c_scal
    mean_curvature_norm = c_h_norm
    frobenius_ii_sq = c_frob_sq
    mean_sectional_curvature = c_mean_k
  end subroutine metric_scalar_curvature

  subroutine rgdesc_solve_pullback(jac_t, desired, cfg, step, residual, clipped, status)
    real(c_double), intent(in) :: jac_t(:, :)
    real(c_double), intent(in) :: desired(:)
    type(rgdesc_pullback_config_t), intent(in) :: cfg
    real(c_double), allocatable, intent(out) :: step(:)
    real(c_double), intent(out) :: residual
    logical, intent(out) :: clipped
    integer(c_int), intent(out) :: status
    integer(c_int8_t) :: c_clipped
    integer(c_size_t) :: n_dof, d

    residual = 0.0_c_double
    clipped = .false.
    n_dof = size(jac_t, 1, kind=c_size_t)
    d = size(jac_t, 2, kind=c_size_t)
    if (size(desired, kind=c_size_t) /= d) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    allocate(step(int(n_dof)))
    status = rgdesc_pullback(jac_t, d, n_dof, desired, c_null_ptr, c_null_ptr, &
        1_c_int8_t, cfg, step, residual, c_clipped)
    clipped = (c_clipped /= 0_c_int8_t)
  end subroutine rgdesc_solve_pullback

end module rgdesc
