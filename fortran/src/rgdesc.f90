!> Modern Fortran OOP wrapper around `rgdesc_ffi` with automatic finalization
!> and Fortran column-major <-> C row-major array handling.
module rgdesc
  use, intrinsic :: iso_c_binding
  use rgdesc_ffi
  implicit none
  private

  public :: rgdesc_plan
  public :: rgdesc_soap_config_t, rgdesc_ace_config_t, rgdesc_pair_config_t
  public :: rgdesc_pullback_config_t, rgdesc_version_t
  public :: RGDESC_OK, RGDESC_CELL_FREE, RGDESC_CELL_ORTHO, RGDESC_CELL_TRICLINIC
  public :: RGDESC_AGG_PER_ATOM, RGDESC_AGG_SYSTEM_MEAN, RGDESC_AGG_SYSTEM_SUM
  public :: rgdesc_abi_version, rgdesc_solve_pullback

  !> Managed descriptor plan handle with deterministic `final` cleanup.
  type :: rgdesc_plan
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    procedure :: init_soap => plan_init_soap
    procedure :: init_ace => plan_init_ace
    procedure :: init_morse => plan_init_morse
    procedure :: dim => plan_dim
    procedure :: eval => plan_eval
    procedure :: eval_jacobian => plan_eval_jacobian
    procedure :: jvp => plan_jvp
    procedure :: vjp => plan_vjp
    procedure :: destroy => plan_destroy
    final :: plan_finalize
  end type rgdesc_plan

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

  subroutine plan_init_morse(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_pair_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_morse(cfg, self%handle)
  end subroutine plan_init_morse

  function make_sys(positions, atomic_numbers) result(sys)
    real(c_double), intent(in), target :: positions(3, *)
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    sys = rgdesc_system_t()
    sys%positions = c_loc(positions(1, 1))
    if (present(atomic_numbers)) then
      sys%n_atoms = int(size(atomic_numbers), c_size_t)
      sys%atomic_numbers = c_loc(atomic_numbers(1))
    end if
  end function make_sys

  function plan_dim(self, positions, n_atoms, atomic_numbers, status) result(d)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target :: positions(3, n_atoms)
    integer, intent(in) :: n_atoms
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(n_atoms)
    integer(c_int), intent(out) :: status
    integer :: d
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: c_dim
    sys = make_sys(positions, atomic_numbers)
    sys%n_atoms = int(n_atoms, c_size_t)
    status = rgdesc_plan_dim(self%handle, sys, c_dim)
    d = int(c_dim)
  end function plan_dim

  !> Evaluate descriptor vector for `positions(3, n_atoms)` (Fortran contiguous
  !> `(3, n_atoms)` matches C contiguous `[x0, y0, z0, x1, y1, z1, ...]`).
  subroutine plan_eval(self, positions, desc, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target :: positions(:, :)
    real(c_double), allocatable, intent(out) :: desc(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d
    integer :: n_atoms

    n_atoms = size(positions, 2)
    sys = make_sys(positions, atomic_numbers)
    sys%n_atoms = int(n_atoms, c_size_t)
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
    real(c_double), intent(in), target :: positions(:, :)
    real(c_double), allocatable, intent(out) :: desc(:)
    real(c_double), allocatable, intent(out) :: jac_t(:, :)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d, n_dof
    integer :: n_atoms

    n_atoms = size(positions, 2)
    n_dof = int(3 * n_atoms, c_size_t)
    sys = make_sys(positions, atomic_numbers)
    sys%n_atoms = int(n_atoms, c_size_t)
    status = rgdesc_plan_dim(self%handle, sys, d)
    if (status /= RGDESC_OK) return
    allocate(desc(int(d)))
    allocate(jac_t(int(n_dof), int(d)))
    status = rgdesc_eval_jacobian(self%handle, sys, desc, d, jac_t, d * n_dof)
  end subroutine plan_eval_jacobian

  subroutine plan_jvp(self, positions, v_cart, out_jvp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target :: positions(:, :)
    real(c_double), intent(in) :: v_cart(:)
    real(c_double), allocatable, intent(out) :: out_jvp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: d
    integer :: n_atoms

    n_atoms = size(positions, 2)
    sys = make_sys(positions, atomic_numbers)
    sys%n_atoms = int(n_atoms, c_size_t)
    status = rgdesc_plan_dim(self%handle, sys, d)
    if (status /= RGDESC_OK) return
    allocate(out_jvp(int(d)))
    status = rgdesc_jvp(self%handle, sys, v_cart, int(size(v_cart), c_size_t), out_jvp, d)
  end subroutine plan_jvp

  subroutine plan_vjp(self, positions, u_desc, out_vjp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in), target :: positions(:, :)
    real(c_double), intent(in) :: u_desc(:)
    real(c_double), allocatable, intent(out) :: out_vjp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), target, optional :: atomic_numbers(:)
    type(rgdesc_system_t) :: sys
    integer(c_size_t) :: n_dof
    integer :: n_atoms

    n_atoms = size(positions, 2)
    n_dof = int(3 * n_atoms, c_size_t)
    sys = make_sys(positions, atomic_numbers)
    sys%n_atoms = int(n_atoms, c_size_t)
    allocate(out_vjp(int(n_dof)))
    status = rgdesc_vjp(self%handle, sys, u_desc, int(size(u_desc), c_size_t), out_vjp, n_dof)
  end subroutine plan_vjp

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

    n_dof = int(size(jac_t, 1), c_size_t)
    d = int(size(jac_t, 2), c_size_t)
    allocate(step(int(n_dof)))
    status = rgdesc_pullback(jac_t, d, n_dof, desired, c_null_ptr, c_null_ptr, &
        1_c_int8_t, cfg, step, residual, c_clipped)
    clipped = (c_clipped /= 0_c_int8_t)
  end subroutine rgdesc_solve_pullback

end module rgdesc
