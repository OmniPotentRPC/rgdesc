!> Fortran types around `rgdesc_ffi` with automatic finalization.
!>
!> Positions have the shape `(3, n_atoms)` and a Jacobian has the shape `(3 * n_moving, D)`,
!> which is the order in memory of the C library. All indices start at 1.
!>
!> Every method that depends on the atoms takes either a `rgdesc_system`, which can hold a cell
!> and frozen atoms, or bare positions with optional atomic numbers for atoms in free space.
!> The analysis of the structure takes a `rgdesc_system`.
module rgdesc
  use, intrinsic :: iso_c_binding
  use rgdesc_ffi
  implicit none
  private

  public :: rgdesc_system, rgdesc_plan, rgdesc_pullback_metric, rgdesc_sparse_environments
  public :: rgdesc_common_neighbors, rgdesc_template_matches
  public :: rgdesc_soap_config_t, rgdesc_ace_config_t, rgdesc_pair_config_t
  public :: rgdesc_pair_angular_chiral_config_t, rgdesc_steinhardt_config_t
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
  public :: RGDESC_STRUCTURE_FCC, RGDESC_STRUCTURE_HCP, RGDESC_STRUCTURE_BCC
  public :: RGDESC_STRUCTURE_ICOSAHEDRAL, RGDESC_STRUCTURE_SIMPLE_CUBIC, RGDESC_STRUCTURE_OTHER
  public :: rgdesc_abi_version, rgdesc_error_message
  public :: rgdesc_solve_pullback, rgdesc_find_active_atoms, rgdesc_soap_to_capnp
  public :: rgdesc_common_neighbor_analysis, rgdesc_adaptive_common_neighbor_analysis
  public :: rgdesc_polyhedral_template_matching, rgdesc_ring_census

  !> Atoms with their species, their cell and the choice of the moving ones. The object owns
  !> copies of all arrays.
  type :: rgdesc_system
    private
    integer(c_int) :: status = RGDESC_ERR_NULL
    real(c_double), allocatable :: positions(:, :)
    integer(c_int32_t), allocatable :: atomic_numbers(:)
    integer(c_int8_t), allocatable :: moving(:)
    integer(c_int) :: cell_kind = RGDESC_CELL_FREE
    real(c_double) :: cell(9) = 0.0_c_double
    integer(c_int8_t) :: periodic(3) = 0_c_int8_t
  contains
    procedure :: init => system_init
    procedure :: set_positions => system_set_positions
    procedure :: n_atoms => system_n_atoms
    procedure :: n_moving => system_n_moving
    procedure :: n_dof => system_n_dof
    procedure, private :: view => system_view
  end type rgdesc_system

  !> Features of every atom with their derivatives in sparse blocks.
  !>
  !> Centre `c` has the blocks `support_offsets(c)` to `support_offsets(c + 1) - 1`, and
  !> `blocks(f, xyz, b)` is the derivative of `features(f, c)` with respect to coordinate `xyz`
  !> of the moving atom `support(b)`. A derivative without a block is zero.
  type :: rgdesc_sparse_environments
    !> Features, shape `(d_atom, n_centers)`.
    real(c_double), allocatable :: features(:, :)
    !> Index of the atom at each centre.
    integer, allocatable :: center_indices(:)
    !> Atomic number of each centre, 0 for a system without atomic numbers.
    integer(c_int32_t), allocatable :: center_species(:)
    !> First block of each centre, and the number of all blocks plus 1 at the end.
    integer, allocatable :: support_offsets(:)
    !> Index of each block's atom among the moving atoms, ascending within a centre.
    integer, allocatable :: support(:)
    !> Derivatives, shape `(d_atom, 3, n_blocks)`.
    real(c_double), allocatable :: blocks(:, :, :)
  end type rgdesc_sparse_environments

  !> Structural class of every atom from the bonds around it, and these bonds.
  !>
  !> Atom `i` has the bonds `offsets(i)` to `offsets(i + 1) - 1`, nearest first. Bond `b` goes to
  !> the image of atom `neighbors(b)` that is displaced by `shifts(k, b)` times lattice vector
  !> `k`. With one cutoff for all atoms every bond is listed at both of its atoms. With a cutoff
  !> for every atom the bonds go to its 12 or 14 nearest neighbours, and these can have nearer
  !> ones and no bond to it.
  type :: rgdesc_common_neighbors
    !> Class of each atom, one of the constants `RGDESC_STRUCTURE_*`.
    integer(c_int32_t), allocatable :: classes(:)
    !> Distance below which two atoms around each atom are bonded.
    real(c_double), allocatable :: cutoffs(:)
    !> First bond of each atom, and the number of all bonds plus 1 at the end.
    integer, allocatable :: offsets(:)
    !> Atom at the other end of each bond.
    integer, allocatable :: neighbors(:)
    !> Lattice shift of the image at the other end of each bond, shape `(3, n_bonds)`.
    integer, allocatable :: shifts(:, :)
    !> Signature of each bond, shape `(3, n_bonds)`: the common neighbours of its two atoms, the
    !> bonds between these, and the bonds in the longest chain of them. The third number is 0
    !> when the second one is above 12. Numbers above 255 are given as 255.
    integer, allocatable :: signatures(:, :)
  end type rgdesc_common_neighbors

  !> Closest template of every atom.
  type :: rgdesc_template_matches
    !> Class of each atom, one of the constants `RGDESC_STRUCTURE_*`.
    integer(c_int32_t), allocatable :: classes(:)
    !> Root of the mean squared distance between the atoms and the points of the template, in
    !> units of the mean distance of the neighbours in it. Infinite for an atom that no template
    !> fits.
    real(c_double), allocatable :: rmsd(:)
    !> Unit quaternions in the order `w, x, y, z` of the rotations from the template to the
    !> atoms, shape `(4, n_atoms)`.
    real(c_double), allocatable :: quaternions(:, :)
    !> Distance of the nearest neighbours in the scaled template. NaN for an atom that no
    !> template fits.
    real(c_double), allocatable :: nearest_distances(:)
  end type rgdesc_template_matches

  !> Managed descriptor plan handle with deterministic `final` cleanup.
  type :: rgdesc_plan
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    procedure :: init_soap => plan_init_soap
    procedure :: init_ace => plan_init_ace
    procedure :: init_invdist => plan_init_invdist
    procedure :: init_morse => plan_init_morse
    procedure :: init_pair_angular_chiral => plan_init_pair_angular_chiral
    procedure :: init_steinhardt => plan_init_steinhardt
    procedure :: init_from_capnp => plan_init_from_capnp
    procedure :: digest_hex => plan_digest_hex
    procedure :: supports_second_order => plan_supports_second_order
    procedure :: destroy => plan_destroy
    generic :: dim => dim_system, dim_positions
    generic :: eval => eval_system, eval_positions
    generic :: eval_jacobian => eval_jacobian_system, eval_jacobian_positions
    generic :: eval_sparse => eval_sparse_system, eval_sparse_positions
    generic :: jvp => jvp_system, jvp_positions
    generic :: vjp => vjp_system, vjp_positions
    generic :: directional_second_derivative => second_derivative_system, &
        second_derivative_positions
    generic :: weighted_hessian_vec => hessian_vec_system, hessian_vec_positions
    procedure, private :: dim_system => plan_dim
    procedure, private :: dim_positions => plan_dim_positions
    procedure, private :: eval_system => plan_eval
    procedure, private :: eval_positions => plan_eval_positions
    procedure, private :: eval_jacobian_system => plan_eval_jacobian
    procedure, private :: eval_jacobian_positions => plan_eval_jacobian_positions
    procedure, private :: eval_sparse_system => plan_eval_sparse
    procedure, private :: eval_sparse_positions => plan_eval_sparse_positions
    procedure, private :: jvp_system => plan_jvp
    procedure, private :: jvp_positions => plan_jvp_positions
    procedure, private :: vjp_system => plan_vjp
    procedure, private :: vjp_positions => plan_vjp_positions
    procedure, private :: second_derivative_system => plan_second_derivative
    procedure, private :: second_derivative_positions => plan_second_derivative_positions
    procedure, private :: hessian_vec_system => plan_hessian_vec
    procedure, private :: hessian_vec_positions => plan_hessian_vec_positions
    final :: plan_finalize
  end type rgdesc_plan

  !> Managed pre-factored constrained Riemannian pullback metric handle with
  !> deterministic `final` cleanup.
  type :: rgdesc_pullback_metric
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    procedure :: destroy => metric_destroy
    procedure :: eff_damping => metric_eff_damping
    procedure :: oas_rho => metric_oas_rho
    procedure :: trace_gram => metric_trace_gram
    procedure :: free_dim => metric_free_dim
    procedure :: n_dof => metric_n_dof
    procedure :: inner => metric_inner
    procedure :: norm => metric_norm
    procedure :: riemannian_gradient => metric_riemannian_gradient
    generic :: init => init_system, init_positions
    generic :: christoffel => christoffel_system, christoffel_positions
    generic :: geodesic_retract => geodesic_system, geodesic_positions
    generic :: curvature_adaptive_retract => adaptive_system, adaptive_positions
    generic :: parallel_transport => transport_system, transport_positions
    generic :: riemannian_hvp => hvp_system, hvp_positions
    generic :: normal_curvature => normal_system, normal_positions
    generic :: sectional_curvature => sectional_system, sectional_positions
    generic :: ricci_curvature => ricci_system, ricci_positions
    generic :: scalar_curvature => scalar_system, scalar_positions
    procedure, private :: init_system => metric_init
    procedure, private :: init_positions => metric_init_positions
    procedure, private :: christoffel_system => metric_christoffel
    procedure, private :: christoffel_positions => metric_christoffel_positions
    procedure, private :: geodesic_system => metric_geodesic
    procedure, private :: geodesic_positions => metric_geodesic_positions
    procedure, private :: adaptive_system => metric_adaptive
    procedure, private :: adaptive_positions => metric_adaptive_positions
    procedure, private :: transport_system => metric_transport
    procedure, private :: transport_positions => metric_transport_positions
    procedure, private :: hvp_system => metric_hvp
    procedure, private :: hvp_positions => metric_hvp_positions
    procedure, private :: normal_system => metric_normal
    procedure, private :: normal_positions => metric_normal_positions
    procedure, private :: sectional_system => metric_sectional
    procedure, private :: sectional_positions => metric_sectional_positions
    procedure, private :: ricci_system => metric_ricci
    procedure, private :: ricci_positions => metric_ricci_positions
    procedure, private :: scalar_system => metric_scalar
    procedure, private :: scalar_positions => metric_scalar_positions
    final :: metric_finalize
  end type rgdesc_pullback_metric

  interface
    pure function c_strlen(text) bind(c, name="strlen")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: text
      integer(c_size_t) :: c_strlen
    end function c_strlen
  end interface

contains

  !> Text of the last error in a call into the library on this thread, empty after a successful
  !> one. A status that this module gives before it calls the library, for arrays or cells that
  !> do not fit together, leaves the text unchanged.
  function rgdesc_error_message() result(message)
    character(len=:), allocatable :: message
    character(kind=c_char), pointer :: text(:)
    type(c_ptr) :: address
    integer :: i

    address = rgdesc_last_error()
    call c_f_pointer(address, text, [c_strlen(address)])
    allocate(character(len=size(text)) :: message)
    do i = 1, size(text)
      message(i:i) = text(i)
    end do
  end function rgdesc_error_message

  ! ---------------------------------------------------------------------------------------------
  ! System
  ! ---------------------------------------------------------------------------------------------

  !> Copy the atoms into the object. `positions(:, a)` are the coordinates of atom `a`, and an
  !> empty `atomic_numbers` means no species.
  !>
  !> Without a cell the atoms are in free space. `cell_lengths` are the three sides of an
  !> orthorhombic cell, and `cell_vectors(:, k)` is lattice vector `k` of a general one. The cell
  !> is periodic along every vector unless `periodic` says otherwise. Derivatives are taken with
  !> respect to the atoms whose `moving` is true, which are all atoms without that argument.
  !>
  !> After an error the object holds no atoms, and an evaluation with it gives the same status.
  subroutine system_init(self, positions, status, atomic_numbers, cell_lengths, cell_vectors, &
      periodic, moving)
    class(rgdesc_system), intent(out) :: self
    real(c_double), intent(in) :: positions(:, :)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    real(c_double), intent(in), optional :: cell_lengths(:)
    real(c_double), intent(in), optional :: cell_vectors(:, :)
    logical, intent(in), optional :: periodic(:)
    logical, intent(in), optional :: moving(:)
    logical :: fits, consistent
    integer :: n

    n = size(positions, 2)
    fits = size(positions, 1) == 3
    if (present(atomic_numbers)) fits = fits .and. any(size(atomic_numbers) == [0, n])
    if (present(cell_lengths)) fits = fits .and. size(cell_lengths) == 3
    if (present(cell_vectors)) fits = fits .and. all(shape(cell_vectors) == 3)
    if (present(periodic)) fits = fits .and. size(periodic) == 3
    if (present(moving)) fits = fits .and. size(moving) == n

    consistent = .not. (present(cell_lengths) .and. present(cell_vectors))
    if (present(periodic) .and. .not. (present(cell_lengths) .or. present(cell_vectors))) then
      consistent = .not. any(periodic)
    end if

    status = RGDESC_OK
    if (.not. consistent) status = RGDESC_ERR_INVALID_GEOMETRY
    if (.not. fits) status = RGDESC_ERR_DIM_MISMATCH
    self%status = status
    if (status /= RGDESC_OK) return

    self%positions = positions
    if (present(atomic_numbers)) then
      if (size(atomic_numbers) > 0) self%atomic_numbers = atomic_numbers
    end if
    if (present(moving)) self%moving = merge(1_c_int8_t, 0_c_int8_t, moving)
    if (present(cell_lengths)) then
      self%cell_kind = RGDESC_CELL_ORTHO
      self%cell([1, 5, 9]) = cell_lengths
      self%periodic = 1_c_int8_t
    else if (present(cell_vectors)) then
      self%cell_kind = RGDESC_CELL_TRICLINIC
      self%cell = reshape(cell_vectors, [9])
      self%periodic = 1_c_int8_t
    end if
    if (present(periodic)) self%periodic = merge(1_c_int8_t, 0_c_int8_t, periodic)
  end subroutine system_init

  !> Move the atoms and keep their number, species, cell and choice of moving ones. After an
  !> error they are where they were.
  subroutine system_set_positions(self, positions, status)
    class(rgdesc_system), intent(inout) :: self
    real(c_double), intent(in) :: positions(:, :)
    integer(c_int), intent(out) :: status

    status = self%status
    if (status /= RGDESC_OK) return
    if (any(shape(positions) /= shape(self%positions))) then
      status = RGDESC_ERR_DIM_MISMATCH
    else
      self%positions = positions
    end if
  end subroutine system_set_positions

  pure function system_n_atoms(self) result(n)
    class(rgdesc_system), intent(in) :: self
    integer :: n
    n = 0
    if (allocated(self%positions)) n = size(self%positions, 2)
  end function system_n_atoms

  pure function system_n_moving(self) result(n)
    class(rgdesc_system), intent(in) :: self
    integer :: n
    n = self%n_atoms()
    if (allocated(self%moving)) n = count(self%moving /= 0_c_int8_t)
  end function system_n_moving

  !> Number of Cartesian coordinates of the moving atoms.
  pure function system_n_dof(self) result(n)
    class(rgdesc_system), intent(in) :: self
    integer :: n
    n = 3 * self%n_moving()
  end function system_n_dof

  !> C view of the system. Its addresses are valid in the calling procedure, where the system
  !> needs the attribute `target` as well.
  subroutine system_view(self, view, status)
    class(rgdesc_system), intent(in), target :: self
    type(rgdesc_system_t), intent(out) :: view
    integer(c_int), intent(out) :: status

    status = self%status
    view%n_atoms = self%n_atoms()
    if (view%n_atoms > 0) then
      view%positions = c_loc(self%positions)
      if (allocated(self%atomic_numbers)) view%atomic_numbers = c_loc(self%atomic_numbers)
      if (allocated(self%moving)) view%moving_mask = c_loc(self%moving)
    end if
    view%cell_kind = self%cell_kind
    view%cell = self%cell
    view%periodic = self%periodic
  end subroutine system_view

  ! ---------------------------------------------------------------------------------------------
  ! Plan
  ! ---------------------------------------------------------------------------------------------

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

  subroutine plan_init_pair_angular_chiral(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_pair_angular_chiral_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_pair_angular_chiral(cfg, self%handle)
  end subroutine plan_init_pair_angular_chiral

  subroutine plan_init_steinhardt(self, cfg, status)
    class(rgdesc_plan), intent(inout) :: self
    type(rgdesc_steinhardt_config_t), intent(in) :: cfg
    integer(c_int), intent(out) :: status
    call self%destroy()
    status = rgdesc_plan_create_steinhardt(cfg, self%handle)
  end subroutine plan_init_steinhardt

  !> Create the plan that a framed binary Cap'n Proto message `RgDescConfig` describes.
  subroutine plan_init_from_capnp(self, message, status)
    class(rgdesc_plan), intent(inout) :: self
    integer(c_int8_t), intent(in), target, contiguous :: message(:)
    integer(c_int), intent(out) :: status
    type(c_ptr) :: bytes

    call self%destroy()
    bytes = c_null_ptr
    if (size(message) > 0) bytes = c_loc(message)
    status = rgdesc_plan_from_capnp(bytes, size(message, kind=c_size_t), self%handle)
  end subroutine plan_init_from_capnp

  !> Framed binary Cap'n Proto message `RgDescConfig` of a SOAP configuration, from which
  !> `init_from_capnp` creates the same plan as `init_soap`.
  subroutine rgdesc_soap_to_capnp(cfg, message, status)
    type(rgdesc_soap_config_t), intent(in) :: cfg
    integer(c_int8_t), allocatable, target, intent(out) :: message(:)
    integer(c_int), intent(out) :: status
    integer(c_size_t) :: length

    status = rgdesc_soap_config_to_capnp(cfg, c_null_ptr, 0_c_size_t, length)
    if (status /= RGDESC_OK) return
    allocate(message(length))
    status = rgdesc_soap_config_to_capnp(cfg, c_loc(message), size(message, kind=c_size_t), length)
  end subroutine rgdesc_soap_to_capnp

  !> SHA-256 digest of everything that determines the features, as 64 hexadecimal digits. It is
  !> blank for a plan that has not been created.
  function plan_digest_hex(self) result(digest)
    class(rgdesc_plan), intent(in) :: self
    character(len=64) :: digest
    character(kind=c_char) :: hex(65)
    integer :: i

    digest = ' '
    if (rgdesc_plan_digest_hex(self%handle, hex) /= RGDESC_OK) return
    do i = 1, len(digest)
      digest(i:i) = hex(i)
    end do
  end function plan_digest_hex

  function plan_supports_second_order(self) result(supported)
    class(rgdesc_plan), intent(in) :: self
    logical :: supported
    supported = (rgdesc_supports_second_order(self%handle) /= 0_c_int)
  end function plan_supports_second_order

  !> C view of the system, valid in the calling procedure, and the number of features for it.
  subroutine plan_prepare(self, system, view, d, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    type(rgdesc_system_t), intent(out) :: view
    integer(c_size_t), intent(out) :: d
    integer(c_int), intent(out) :: status

    d = 0_c_size_t
    call system%view(view, status)
    if (status == RGDESC_OK) status = rgdesc_plan_dim(self%handle, view, d)
  end subroutine plan_prepare

  !> Number of features for this system, 0 when `status` reports an error.
  function plan_dim(self, system, status) result(d)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    integer(c_int), intent(out) :: status
    integer :: d
    type(rgdesc_system_t) :: view
    integer(c_size_t) :: c_dim

    call plan_prepare(self, system, view, c_dim, status)
    d = int(c_dim)
  end function plan_dim

  function plan_dim_positions(self, positions, n_atoms, atomic_numbers, status) result(d)
    class(rgdesc_plan), intent(in) :: self
    integer, intent(in) :: n_atoms
    real(c_double), intent(in) :: positions(3, n_atoms)
    integer(c_int32_t), intent(in), optional :: atomic_numbers(n_atoms)
    integer(c_int), intent(out) :: status
    integer :: d
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    d = self%dim(system, status)
  end function plan_dim_positions

  !> Evaluate the features.
  subroutine plan_eval(self, system, desc, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    real(c_double), allocatable, intent(out) :: desc(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer(c_size_t) :: d

    call plan_prepare(self, system, view, d, status)
    if (status /= RGDESC_OK) return
    allocate(desc(d))
    status = rgdesc_eval(self%handle, view, desc, d)
  end subroutine plan_eval

  subroutine plan_eval_positions(self, positions, desc, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), allocatable, intent(out) :: desc(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%eval(system, desc, status)
  end subroutine plan_eval_positions

  !> Evaluate the features and their Jacobian. Column `r` of `jac_t(3 * n_moving, D)` is the
  !> gradient of feature `r` with respect to the coordinates of the moving atoms.
  subroutine plan_eval_jacobian(self, system, desc, jac_t, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    real(c_double), allocatable, intent(out) :: desc(:)
    real(c_double), allocatable, intent(out) :: jac_t(:, :)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer(c_size_t) :: d, n_dof

    call plan_prepare(self, system, view, d, status)
    if (status /= RGDESC_OK) return
    n_dof = system%n_dof()
    allocate(desc(d), jac_t(n_dof, d))
    status = rgdesc_eval_jacobian(self%handle, view, desc, d, jac_t, d * n_dof)
  end subroutine plan_eval_jacobian

  subroutine plan_eval_jacobian_positions(self, positions, desc, jac_t, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), allocatable, intent(out) :: desc(:)
    real(c_double), allocatable, intent(out) :: jac_t(:, :)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%eval_jacobian(system, desc, jac_t, status)
  end subroutine plan_eval_jacobian_positions

  !> Evaluate the features of every atom and their derivatives with respect to the moving atoms
  !> within the cutoff.
  !>
  !> The features are those of a plan with `RGDESC_AGG_PER_ATOM` and the normalization of this
  !> plan, whichever aggregation this plan has. Only SOAP plans implement it.
  subroutine plan_eval_sparse(self, system, environments, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    type(rgdesc_sparse_environments), intent(out) :: environments
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    type(c_ptr) :: handle
    type(rgdesc_sparse_t), pointer :: raw
    integer(c_int32_t), pointer :: species(:)
    real(c_double), pointer :: features(:, :), blocks(:, :, :)

    call system%view(view, status)
    if (status /= RGDESC_OK) return
    status = rgdesc_eval_sparse(self%handle, view, handle)
    if (status /= RGDESC_OK) return

    ! The library gives no address for an array without elements.
    call c_f_pointer(handle, raw)
    allocate(environments%features(raw%d_atom, raw%n_centers))
    allocate(environments%center_species(raw%n_centers))
    allocate(environments%blocks(raw%d_atom, 3, raw%n_blocks))
    if (size(environments%features) > 0) then
      call c_f_pointer(raw%features, features, shape(environments%features))
      environments%features = features
    end if
    if (raw%n_centers > 0) then
      call c_f_pointer(raw%center_species, species, [raw%n_centers])
      environments%center_species = species
    end if
    if (size(environments%blocks) > 0) then
      call c_f_pointer(raw%blocks, blocks, shape(environments%blocks))
      environments%blocks = blocks
    end if
    environments%center_indices = one_based(raw%center_indices, raw%n_centers)
    environments%support_offsets = one_based(raw%support_offsets, raw%n_centers + 1)
    environments%support = one_based(raw%support, raw%n_blocks)
    call rgdesc_sparse_free(handle)
  end subroutine plan_eval_sparse

  subroutine plan_eval_sparse_positions(self, positions, environments, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    type(rgdesc_sparse_environments), intent(out) :: environments
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%eval_sparse(system, environments, status)
  end subroutine plan_eval_sparse_positions

  !> `n` indices that start at 0, counted from 1. The address may be null for `n = 0`.
  function one_based(address, n) result(indices)
    type(c_ptr), intent(in) :: address
    integer(c_size_t), intent(in) :: n
    integer, allocatable :: indices(:)
    integer(c_size_t), pointer :: zero_based(:)

    allocate(indices(n))
    if (n == 0) return
    call c_f_pointer(address, zero_based, [n])
    indices = int(zero_based) + 1
  end function one_based

  !> Product of the Jacobian with a displacement of the moving atoms.
  subroutine plan_jvp(self, system, v_cart, out_jvp, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: v_cart(:)
    real(c_double), allocatable, intent(out) :: out_jvp(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer(c_size_t) :: d

    call plan_prepare(self, system, view, d, status)
    if (status /= RGDESC_OK) return
    allocate(out_jvp(d))
    status = rgdesc_jvp(self%handle, view, v_cart, size(v_cart, kind=c_size_t), out_jvp, d)
  end subroutine plan_jvp

  subroutine plan_jvp_positions(self, positions, v_cart, out_jvp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: v_cart(:)
    real(c_double), allocatable, intent(out) :: out_jvp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%jvp(system, v_cart, out_jvp, status)
  end subroutine plan_jvp_positions

  !> Product of the transposed Jacobian with one number for each feature.
  subroutine plan_vjp(self, system, u_desc, out_vjp, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: u_desc(:)
    real(c_double), allocatable, intent(out) :: out_vjp(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(out_vjp(system%n_dof()))
    status = rgdesc_vjp(self%handle, view, u_desc, size(u_desc, kind=c_size_t), &
        out_vjp, size(out_vjp, kind=c_size_t))
  end subroutine plan_vjp

  subroutine plan_vjp_positions(self, positions, u_desc, out_vjp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: u_desc(:)
    real(c_double), allocatable, intent(out) :: out_vjp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%vjp(system, u_desc, out_vjp, status)
  end subroutine plan_vjp_positions

  !> Second derivative of every feature along the displacements `u` and `v`.
  subroutine plan_second_derivative(self, system, u, v, out_d2, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: out_d2(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer(c_size_t) :: d

    if (size(u) /= size(v)) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    call plan_prepare(self, system, view, d, status)
    if (status /= RGDESC_OK) return
    allocate(out_d2(d))
    status = rgdesc_directional_second_derivative( &
        self%handle, view, u, v, size(u, kind=c_size_t), out_d2, d)
  end subroutine plan_second_derivative

  subroutine plan_second_derivative_positions(self, positions, u, v, out_d2, status, &
      atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: out_d2(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%directional_second_derivative(system, u, v, out_d2, status)
  end subroutine plan_second_derivative_positions

  !> Hessian of the features summed with the weights `w`, times the displacement `v`.
  subroutine plan_hessian_vec(self, system, w, v, out_hvp, status)
    class(rgdesc_plan), intent(in) :: self
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: w(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: out_hvp(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(out_hvp(system%n_dof()))
    status = rgdesc_weighted_hessian_vec( &
        self%handle, view, w, size(w, kind=c_size_t), v, size(v, kind=c_size_t), &
        out_hvp, size(out_hvp, kind=c_size_t))
  end subroutine plan_hessian_vec

  subroutine plan_hessian_vec_positions(self, positions, w, v, out_hvp, status, atomic_numbers)
    class(rgdesc_plan), intent(in) :: self
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: w(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: out_hvp(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%weighted_hessian_vec(system, w, v, out_hvp, status)
  end subroutine plan_hessian_vec_positions

  ! ---------------------------------------------------------------------------------------------
  ! Pullback metric
  ! ---------------------------------------------------------------------------------------------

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

  !> Factorize the metric at the system. Without `damping`, or with 0, the damping follows from
  !> the closed-form shrinkage estimate. `weights` has one number for each feature, `frozen_mask`
  !> one for each coordinate of the moving atoms, non-zero for a coordinate that stays.
  subroutine metric_init(self, plan, system, status, remove_translation, damping, weights, &
      frozen_mask)
    class(rgdesc_pullback_metric), intent(inout) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    integer(c_int), intent(out) :: status
    logical, intent(in), optional :: remove_translation
    real(c_double), intent(in), optional :: damping
    real(c_double), intent(in), target, contiguous, optional :: weights(:)
    integer(c_int8_t), intent(in), target, contiguous, optional :: frozen_mask(:)
    type(rgdesc_system_t) :: view
    type(c_ptr) :: c_weights, c_frozen
    integer(c_size_t) :: weights_len, frozen_len
    integer(c_int8_t) :: remove
    real(c_double) :: c_damping

    call self%destroy()
    call system%view(view, status)
    if (status /= RGDESC_OK) return

    c_weights = c_null_ptr
    weights_len = 0_c_size_t
    if (present(weights)) then
      weights_len = size(weights, kind=c_size_t)
      if (weights_len > 0) c_weights = c_loc(weights)
    end if
    c_frozen = c_null_ptr
    frozen_len = 0_c_size_t
    if (present(frozen_mask)) then
      frozen_len = size(frozen_mask, kind=c_size_t)
      if (frozen_len > 0) c_frozen = c_loc(frozen_mask)
    end if
    remove = 0_c_int8_t
    if (present(remove_translation)) remove = merge(1_c_int8_t, 0_c_int8_t, remove_translation)
    c_damping = 0.0_c_double
    if (present(damping)) c_damping = damping

    self%handle = rgdesc_pullback_metric_create( &
        plan%handle, view, c_weights, weights_len, c_frozen, frozen_len, remove, c_damping, status)
  end subroutine metric_init

  subroutine metric_init_positions(self, plan, positions, status, atomic_numbers, &
      remove_translation, damping, weights, frozen_mask)
    class(rgdesc_pullback_metric), intent(inout) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    logical, intent(in), optional :: remove_translation
    real(c_double), intent(in), optional :: damping
    real(c_double), intent(in), target, contiguous, optional :: weights(:)
    integer(c_int8_t), intent(in), target, contiguous, optional :: frozen_mask(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%init(plan, system, status, remove_translation, damping, weights, frozen_mask)
  end subroutine metric_init_positions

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

  !> `RGDESC_OK` if the metric exists and every vector whose size is given has one number for
  !> each of its coordinates.
  function metric_check(self, sizes) result(status)
    class(rgdesc_pullback_metric), intent(in) :: self
    integer, intent(in) :: sizes(:)
    integer(c_int) :: status

    status = RGDESC_OK
    if (any(sizes /= self%n_dof())) status = RGDESC_ERR_DIM_MISMATCH
    if (.not. c_associated(self%handle)) status = RGDESC_ERR_NULL
  end function metric_check

  subroutine metric_inner(self, u, v, val, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: val
    integer(c_int), intent(out) :: status

    val = 0.0_c_double
    status = metric_check(self, [size(u), size(v)])
    if (status /= RGDESC_OK) return
    status = rgdesc_pullback_metric_inner(self%handle, u, v, size(u, kind=c_size_t), val)
  end subroutine metric_inner

  subroutine metric_norm(self, v, val, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: val
    integer(c_int), intent(out) :: status

    val = 0.0_c_double
    status = rgdesc_pullback_metric_norm(self%handle, v, size(v, kind=c_size_t), val)
  end subroutine metric_norm

  subroutine metric_riemannian_gradient(self, euc_grad, rgrad, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    real(c_double), intent(in) :: euc_grad(:)
    real(c_double), allocatable, intent(out) :: rgrad(:)
    integer(c_int), intent(out) :: status

    status = metric_check(self, [size(euc_grad)])
    if (status /= RGDESC_OK) return
    allocate(rgrad(size(euc_grad)))
    status = rgdesc_pullback_metric_riemannian_gradient( &
        self%handle, euc_grad, size(euc_grad, kind=c_size_t), rgrad)
  end subroutine metric_riemannian_gradient

  subroutine metric_christoffel(self, plan, system, u, v, gamma_out, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: gamma_out(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    status = metric_check(self, [size(u), size(v)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(gamma_out(size(u)))
    status = rgdesc_pullback_metric_christoffel( &
        self%handle, plan%handle, view, u, v, size(u, kind=c_size_t), gamma_out)
  end subroutine metric_christoffel

  subroutine metric_christoffel_positions(self, plan, positions, u, v, gamma_out, status, &
      atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: gamma_out(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%christoffel(plan, system, u, v, gamma_out, status)
  end subroutine metric_christoffel_positions

  subroutine metric_geodesic(self, plan, system, v, step_out, kappa_normal, accel_ratio, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: step_out(:)
    real(c_double), intent(out), target :: kappa_normal
    real(c_double), intent(out), target :: accel_ratio
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    kappa_normal = 0.0_c_double
    accel_ratio = 0.0_c_double
    status = metric_check(self, [size(v)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(step_out(size(v)))
    status = rgdesc_pullback_metric_geodesic_retract( &
        self%handle, plan%handle, view, v, size(v, kind=c_size_t), step_out, &
        c_loc(kappa_normal), c_loc(accel_ratio))
  end subroutine metric_geodesic

  subroutine metric_geodesic_positions(self, plan, positions, v, step_out, kappa_normal, &
      accel_ratio, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: step_out(:)
    real(c_double), intent(out) :: kappa_normal
    real(c_double), intent(out) :: accel_ratio
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%geodesic_retract(plan, system, v, step_out, kappa_normal, accel_ratio, status)
  end subroutine metric_geodesic_positions

  subroutine metric_adaptive(self, plan, system, v, step_out, step_scale, clipped, kappa_normal, &
      curvature_radius, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: step_out(:)
    real(c_double), intent(out), target :: step_scale
    logical, intent(out) :: clipped
    real(c_double), intent(out), target :: kappa_normal
    real(c_double), intent(out), target :: curvature_radius
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer(c_int8_t), target :: c_clipped

    step_scale = 1.0_c_double
    clipped = .false.
    kappa_normal = 0.0_c_double
    curvature_radius = 0.0_c_double
    status = metric_check(self, [size(v)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(step_out(size(v)))
    c_clipped = 0_c_int8_t
    status = rgdesc_pullback_metric_curvature_adaptive_retract( &
        self%handle, plan%handle, view, v, size(v, kind=c_size_t), step_out, &
        c_loc(step_scale), c_loc(c_clipped), c_loc(kappa_normal), c_loc(curvature_radius))
    clipped = (c_clipped /= 0_c_int8_t)
  end subroutine metric_adaptive

  subroutine metric_adaptive_positions(self, plan, positions, v, step_out, step_scale, clipped, &
      kappa_normal, curvature_radius, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: step_out(:)
    real(c_double), intent(out) :: step_scale
    logical, intent(out) :: clipped
    real(c_double), intent(out) :: kappa_normal
    real(c_double), intent(out) :: curvature_radius
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%curvature_adaptive_retract(plan, system, v, step_out, step_scale, clipped, &
        kappa_normal, curvature_radius, status)
  end subroutine metric_adaptive_positions

  subroutine metric_transport(self, plan, system, v, w, out_vec, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(in) :: w(:)
    real(c_double), allocatable, intent(out) :: out_vec(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    status = metric_check(self, [size(v), size(w)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(out_vec(size(v)))
    status = rgdesc_pullback_metric_parallel_transport( &
        self%handle, plan%handle, view, v, w, size(v, kind=c_size_t), out_vec)
  end subroutine metric_transport

  subroutine metric_transport_positions(self, plan, positions, v, w, out_vec, status, &
      atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(in) :: w(:)
    real(c_double), allocatable, intent(out) :: out_vec(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%parallel_transport(plan, system, v, w, out_vec, status)
  end subroutine metric_transport_positions

  subroutine metric_hvp(self, plan, system, euc_grad, euc_hvp, v, rhvp_out, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: euc_grad(:)
    real(c_double), intent(in) :: euc_hvp(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: rhvp_out(:)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    status = metric_check(self, [size(euc_grad), size(euc_hvp), size(v)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(rhvp_out(size(v)))
    status = rgdesc_pullback_metric_riemannian_hvp( &
        self%handle, plan%handle, view, euc_grad, euc_hvp, v, size(v, kind=c_size_t), rhvp_out)
  end subroutine metric_hvp

  subroutine metric_hvp_positions(self, plan, positions, euc_grad, euc_hvp, v, rhvp_out, status, &
      atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: euc_grad(:)
    real(c_double), intent(in) :: euc_hvp(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), allocatable, intent(out) :: rhvp_out(:)
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%riemannian_hvp(plan, system, euc_grad, euc_hvp, v, rhvp_out, status)
  end subroutine metric_hvp_positions

  subroutine metric_normal(self, plan, system, v, kappa_normal, curvature_radius, accel_ratio, &
      status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out), target :: kappa_normal
    real(c_double), intent(out), target :: curvature_radius
    real(c_double), intent(out), target :: accel_ratio
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    kappa_normal = 0.0_c_double
    curvature_radius = 0.0_c_double
    accel_ratio = 0.0_c_double
    status = metric_check(self, [size(v)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    status = rgdesc_pullback_metric_normal_curvature( &
        self%handle, plan%handle, view, v, size(v, kind=c_size_t), &
        c_loc(kappa_normal), c_loc(curvature_radius), c_loc(accel_ratio))
  end subroutine metric_normal

  subroutine metric_normal_positions(self, plan, positions, v, kappa_normal, curvature_radius, &
      accel_ratio, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: kappa_normal
    real(c_double), intent(out) :: curvature_radius
    real(c_double), intent(out) :: accel_ratio
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%normal_curvature(plan, system, v, kappa_normal, curvature_radius, accel_ratio, &
        status)
  end subroutine metric_normal_positions

  subroutine metric_sectional(self, plan, system, u, v, k_out, riemann_out, area_sq_out, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out), target :: k_out
    real(c_double), intent(out), target :: riemann_out
    real(c_double), intent(out), target :: area_sq_out
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    k_out = 0.0_c_double
    riemann_out = 0.0_c_double
    area_sq_out = 0.0_c_double
    status = metric_check(self, [size(u), size(v)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    status = rgdesc_pullback_metric_sectional_curvature( &
        self%handle, plan%handle, view, u, v, size(u, kind=c_size_t), &
        c_loc(k_out), c_loc(riemann_out), c_loc(area_sq_out))
  end subroutine metric_sectional

  subroutine metric_sectional_positions(self, plan, positions, u, v, k_out, riemann_out, &
      area_sq_out, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(in) :: v(:)
    real(c_double), intent(out) :: k_out
    real(c_double), intent(out) :: riemann_out
    real(c_double), intent(out) :: area_sq_out
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%sectional_curvature(plan, system, u, v, k_out, riemann_out, area_sq_out, status)
  end subroutine metric_sectional_positions

  subroutine metric_ricci(self, plan, system, u, ricci_uu, normalized_ricci, &
      mean_curvature_norm, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(out), target :: ricci_uu
    real(c_double), intent(out), target :: normalized_ricci
    real(c_double), intent(out), target :: mean_curvature_norm
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    ricci_uu = 0.0_c_double
    normalized_ricci = 0.0_c_double
    mean_curvature_norm = 0.0_c_double
    status = metric_check(self, [size(u)])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    status = rgdesc_pullback_metric_ricci_curvature( &
        self%handle, plan%handle, view, u, size(u, kind=c_size_t), &
        c_loc(ricci_uu), c_loc(normalized_ricci), c_loc(mean_curvature_norm))
  end subroutine metric_ricci

  subroutine metric_ricci_positions(self, plan, positions, u, ricci_uu, normalized_ricci, &
      mean_curvature_norm, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(in) :: u(:)
    real(c_double), intent(out) :: ricci_uu
    real(c_double), intent(out) :: normalized_ricci
    real(c_double), intent(out) :: mean_curvature_norm
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%ricci_curvature(plan, system, u, ricci_uu, normalized_ricci, mean_curvature_norm, &
        status)
  end subroutine metric_ricci_positions

  subroutine metric_scalar(self, plan, system, scalar_curvature, mean_curvature_norm, &
      frobenius_ii_sq, mean_sectional_curvature, status)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(out), target :: scalar_curvature
    real(c_double), intent(out), target :: mean_curvature_norm
    real(c_double), intent(out), target :: frobenius_ii_sq
    real(c_double), intent(out), target :: mean_sectional_curvature
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view

    scalar_curvature = 0.0_c_double
    mean_curvature_norm = 0.0_c_double
    frobenius_ii_sq = 0.0_c_double
    mean_sectional_curvature = 0.0_c_double
    status = metric_check(self, [integer ::])
    if (status == RGDESC_OK) call system%view(view, status)
    if (status /= RGDESC_OK) return
    status = rgdesc_pullback_metric_scalar_curvature( &
        self%handle, plan%handle, view, c_loc(scalar_curvature), c_loc(mean_curvature_norm), &
        c_loc(frobenius_ii_sq), c_loc(mean_sectional_curvature))
  end subroutine metric_scalar

  subroutine metric_scalar_positions(self, plan, positions, scalar_curvature, &
      mean_curvature_norm, frobenius_ii_sq, mean_sectional_curvature, status, atomic_numbers)
    class(rgdesc_pullback_metric), intent(in) :: self
    class(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: positions(:, :)
    real(c_double), intent(out) :: scalar_curvature
    real(c_double), intent(out) :: mean_curvature_norm
    real(c_double), intent(out) :: frobenius_ii_sq
    real(c_double), intent(out) :: mean_sectional_curvature
    integer(c_int), intent(out) :: status
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    type(rgdesc_system) :: system

    call system%init(positions, status, atomic_numbers)
    call self%scalar_curvature(plan, system, scalar_curvature, mean_curvature_norm, &
        frobenius_ii_sq, mean_sectional_curvature, status)
  end subroutine metric_scalar_positions

  ! ---------------------------------------------------------------------------------------------
  ! Functions of a Jacobian or of features
  ! ---------------------------------------------------------------------------------------------

  !> Cartesian step that changes the features by `desired` within the damping and the trust
  !> radius of `cfg`. `jac_t(n_dof, D)` is the Jacobian of `eval_jacobian`.
  !>
  !> `weights` has one positive number for each feature, by default 1. `frozen_mask` has one for
  !> each coordinate, non-zero for a coordinate that stays. The step contains no translation of
  !> all atoms unless `remove_translation` is false.
  subroutine rgdesc_solve_pullback(jac_t, desired, cfg, step, residual, clipped, status, &
      weights, frozen_mask, remove_translation)
    real(c_double), intent(in) :: jac_t(:, :)
    real(c_double), intent(in) :: desired(:)
    type(rgdesc_pullback_config_t), intent(in) :: cfg
    real(c_double), allocatable, intent(out) :: step(:)
    real(c_double), intent(out) :: residual
    logical, intent(out) :: clipped
    integer(c_int), intent(out) :: status
    real(c_double), intent(in), target, contiguous, optional :: weights(:)
    integer(c_int8_t), intent(in), target, contiguous, optional :: frozen_mask(:)
    logical, intent(in), optional :: remove_translation
    type(c_ptr) :: c_weights, c_frozen
    integer(c_int8_t) :: remove, c_clipped
    logical :: fits
    integer :: n_dof, d

    residual = 0.0_c_double
    clipped = .false.
    n_dof = size(jac_t, 1)
    d = size(jac_t, 2)
    fits = size(desired) == d
    c_weights = c_null_ptr
    if (present(weights)) then
      fits = fits .and. any(size(weights) == [0, d])
      if (size(weights) > 0) c_weights = c_loc(weights)
    end if
    c_frozen = c_null_ptr
    if (present(frozen_mask)) then
      fits = fits .and. any(size(frozen_mask) == [0, n_dof])
      if (size(frozen_mask) > 0) c_frozen = c_loc(frozen_mask)
    end if
    if (.not. fits) then
      status = RGDESC_ERR_DIM_MISMATCH
      return
    end if
    remove = 1_c_int8_t
    if (present(remove_translation)) remove = merge(1_c_int8_t, 0_c_int8_t, remove_translation)

    allocate(step(n_dof))
    c_clipped = 0_c_int8_t
    status = rgdesc_pullback(jac_t, int(d, c_size_t), int(n_dof, c_size_t), desired, c_weights, &
        c_frozen, remove, cfg, step, residual, c_clipped)
    clipped = (c_clipped /= 0_c_int8_t)
  end subroutine rgdesc_solve_pullback

  !> Atoms whose features stand out by more than `k_sigma` robust standard deviations.
  !>
  !> `per_atom_a(:, a)` are the features of atom `a`. With `per_atom_b` the change of the
  !> features between the two configurations is examined, otherwise the deviation of every atom
  !> from the median of all atoms. `scores` gives the robust z-score of every atom.
  subroutine rgdesc_find_active_atoms(per_atom_a, k_sigma, active, status, per_atom_b, scores)
    real(c_double), intent(in) :: per_atom_a(:, :)
    real(c_double), intent(in) :: k_sigma
    logical, allocatable, intent(out) :: active(:)
    integer(c_int), intent(out) :: status
    real(c_double), intent(in), target, contiguous, optional :: per_atom_b(:, :)
    real(c_double), allocatable, intent(out), optional :: scores(:)
    integer(c_int8_t), allocatable :: mask(:)
    real(c_double), allocatable, target :: z(:)
    type(c_ptr) :: second
    integer :: n_atoms, d_atom

    d_atom = size(per_atom_a, 1)
    n_atoms = size(per_atom_a, 2)
    second = c_null_ptr
    if (present(per_atom_b)) then
      if (any(shape(per_atom_b) /= shape(per_atom_a))) then
        status = RGDESC_ERR_DIM_MISMATCH
        return
      end if
      if (size(per_atom_b) > 0) second = c_loc(per_atom_b)
    end if
    ! One element more, because an array without elements has no address.
    allocate(mask(n_atoms), z(n_atoms + 1))
    status = rgdesc_active_atoms(per_atom_a, second, int(n_atoms, c_size_t), &
        int(d_atom, c_size_t), k_sigma, mask, c_loc(z))
    if (status /= RGDESC_OK) return
    active = mask /= 0_c_int8_t
    if (present(scores)) scores = z(:n_atoms)
  end subroutine rgdesc_find_active_atoms

  ! ---------------------------------------------------------------------------------------------
  ! Structure of crystals and clusters
  ! ---------------------------------------------------------------------------------------------

  !> Classify every atom by the bonds around it, where two atoms closer than `cutoff` are bonded.
  !>
  !> For a close-packed crystal the cutoff belongs between the first and the second shell of
  !> neighbours, for a body-centred one between the second and the third.
  subroutine rgdesc_common_neighbor_analysis(system, cutoff, analysis, status)
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: cutoff
    type(rgdesc_common_neighbors), intent(out) :: analysis
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    type(c_ptr) :: handle

    call system%view(view, status)
    if (status == RGDESC_OK) status = rgdesc_structure_cna(view, cutoff, handle)
    if (status == RGDESC_OK) call take_common_neighbors(handle, analysis)
  end subroutine rgdesc_common_neighbor_analysis

  !> Classify every atom by the bonds around it, with a cutoff from the distances of its 12 or 14
  !> nearest neighbours.
  !>
  !> An atom with fewer than 12 neighbours has no bond, the cutoff 0 and the class
  !> `RGDESC_STRUCTURE_OTHER`.
  subroutine rgdesc_adaptive_common_neighbor_analysis(system, analysis, status)
    class(rgdesc_system), intent(in), target :: system
    type(rgdesc_common_neighbors), intent(out) :: analysis
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    type(c_ptr) :: handle

    call system%view(view, status)
    if (status == RGDESC_OK) status = rgdesc_structure_adaptive_cna(view, handle)
    if (status == RGDESC_OK) call take_common_neighbors(handle, analysis)
  end subroutine rgdesc_adaptive_common_neighbor_analysis

  !> Copy the result of the library and release it.
  subroutine take_common_neighbors(handle, analysis)
    type(c_ptr), intent(in) :: handle
    type(rgdesc_common_neighbors), intent(out) :: analysis
    type(rgdesc_cna_t), pointer :: raw
    integer(c_int32_t), pointer :: classes(:), shifts(:, :)
    integer(c_int8_t), pointer :: signatures(:, :)
    real(c_double), pointer :: cutoffs(:)

    ! The library gives no address for an array without elements.
    call c_f_pointer(handle, raw)
    allocate(analysis%classes(raw%n_atoms), analysis%cutoffs(raw%n_atoms))
    allocate(analysis%shifts(3, raw%n_bonds), analysis%signatures(3, raw%n_bonds))
    if (raw%n_atoms > 0) then
      call c_f_pointer(raw%classes, classes, [raw%n_atoms])
      call c_f_pointer(raw%cutoffs, cutoffs, [raw%n_atoms])
      analysis%classes = classes
      analysis%cutoffs = cutoffs
    end if
    if (raw%n_bonds > 0) then
      call c_f_pointer(raw%shifts, shifts, shape(analysis%shifts))
      call c_f_pointer(raw%signatures, signatures, shape(analysis%signatures))
      analysis%shifts = shifts
      ! The bytes have no sign, and those above 127 are negative numbers in Fortran.
      analysis%signatures = iand(int(signatures), 255)
    end if
    analysis%offsets = one_based(raw%offsets, raw%n_atoms + 1)
    analysis%neighbors = one_based(raw%neighbors, raw%n_bonds)
    call rgdesc_cna_free(handle)
  end subroutine take_common_neighbors

  !> Compare the neighbours of every atom with ideal structures.
  !>
  !> An atom gets the class of the closest template when its deviation is at most `rmsd_max`,
  !> which is not negative and can be infinite. The cubic templates have the axes of the unit
  !> cell along the coordinates. The layers of the hexagonal one are normal to `z`, with a
  !> neighbour along `x`.
  subroutine rgdesc_polyhedral_template_matching(system, rmsd_max, matches, status)
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: rmsd_max
    type(rgdesc_template_matches), intent(out) :: matches
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer :: n

    call system%view(view, status)
    if (status /= RGDESC_OK) return
    n = system%n_atoms()
    allocate(matches%classes(n), matches%rmsd(n), matches%quaternions(4, n), &
        matches%nearest_distances(n))
    status = rgdesc_structure_ptm(view, rmsd_max, matches%classes, matches%rmsd, &
        matches%quaternions, matches%nearest_distances)
  end subroutine rgdesc_polyhedral_template_matching

  !> Count the rings of three, four and five bonded atoms in which no other two atoms are bonded,
  !> where two atoms closer than `cutoff` are bonded.
  !>
  !> `counts` are the numbers of triangles, squares and pentagons, and `atoms(:, i)` those
  !> through atom `i`. A periodic system gives the status `RGDESC_ERR_INVALID_CONFIG`.
  subroutine rgdesc_ring_census(system, cutoff, counts, atoms, status)
    class(rgdesc_system), intent(in), target :: system
    real(c_double), intent(in) :: cutoff
    integer, intent(out) :: counts(3)
    integer, allocatable, intent(out) :: atoms(:, :)
    integer(c_int), intent(out) :: status
    type(rgdesc_system_t) :: view
    integer(c_size_t) :: c_counts(3)
    integer(c_int32_t), allocatable :: c_atoms(:, :)

    counts = 0
    call system%view(view, status)
    if (status /= RGDESC_OK) return
    allocate(c_atoms(3, system%n_atoms()))
    status = rgdesc_structure_rings(view, cutoff, c_counts, c_atoms)
    if (status /= RGDESC_OK) return
    counts = int(c_counts)
    atoms = int(c_atoms)
  end subroutine rgdesc_ring_census

end module rgdesc
