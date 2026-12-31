!> Low-level ISO_C_BINDING interface to `include/rgdesc.h`.
module rgdesc_ffi
  use, intrinsic :: iso_c_binding
  implicit none
  public

  integer(c_int32_t), parameter :: RGDESC_ABI_MAJOR = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_ABI_MINOR = 4_c_int32_t

  integer(c_int), parameter :: RGDESC_OK = 0_c_int
  integer(c_int), parameter :: RGDESC_ERR_NULL = -1_c_int
  integer(c_int), parameter :: RGDESC_ERR_INVALID_CONFIG = -2_c_int
  integer(c_int), parameter :: RGDESC_ERR_INVALID_GEOMETRY = -3_c_int
  integer(c_int), parameter :: RGDESC_ERR_DIM_MISMATCH = -4_c_int
  integer(c_int), parameter :: RGDESC_ERR_ABI_MISMATCH = -5_c_int
  integer(c_int), parameter :: RGDESC_ERR_SOLVER = -6_c_int
  integer(c_int), parameter :: RGDESC_ERR_PANIC = -7_c_int

  integer(c_int), parameter :: RGDESC_CELL_FREE = 0_c_int
  integer(c_int), parameter :: RGDESC_CELL_ORTHO = 1_c_int
  integer(c_int), parameter :: RGDESC_CELL_TRICLINIC = 2_c_int

  integer(c_int32_t), parameter :: RGDESC_SMOOTHING_SHIFTED_COSINE = 0_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_SMOOTHING_POLYNOMIAL_C2 = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_SMOOTHING_NONE = 2_c_int32_t

  integer(c_int32_t), parameter :: RGDESC_RADIAL_GTO = 0_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_RADIAL_CHEBYSHEV = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_RADIAL_SPHERICAL_BESSEL = 2_c_int32_t

  integer(c_int32_t), parameter :: RGDESC_AGG_PER_ATOM = 0_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_AGG_SYSTEM_MEAN = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_AGG_SYSTEM_SUM = 2_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_AGG_SPECIES_MEAN = 3_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_AGG_SPECIES_LEFTOVER = 4_c_int32_t

  integer(c_int32_t), parameter :: RGDESC_NORM_NONE = 0_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_NORM_L2_UNIT = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_NORM_CONTRACTIVE_L2 = 2_c_int32_t

  integer(c_int32_t), parameter :: RGDESC_STRUCTURE_FCC = 0_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_STRUCTURE_HCP = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_STRUCTURE_BCC = 2_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_STRUCTURE_ICOSAHEDRAL = 3_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_STRUCTURE_SIMPLE_CUBIC = 4_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_STRUCTURE_OTHER = 5_c_int32_t

  type, bind(c) :: rgdesc_version_t
    integer(c_int32_t) :: major = RGDESC_ABI_MAJOR
    integer(c_int32_t) :: minor = RGDESC_ABI_MINOR
  end type rgdesc_version_t

  type, bind(c) :: rgdesc_system_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    integer(c_size_t) :: n_atoms = 0_c_size_t
    type(c_ptr) :: positions = c_null_ptr
    type(c_ptr) :: atomic_numbers = c_null_ptr
    type(c_ptr) :: moving_mask = c_null_ptr
    integer(c_int) :: cell_kind = RGDESC_CELL_FREE
    real(c_double) :: cell(9) = 0.0_c_double
    integer(c_int8_t) :: periodic(3) = 0_c_int8_t
  end type rgdesc_system_t

  type, bind(c) :: rgdesc_soap_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: cutoff = 4.0_c_double
    integer(c_int32_t) :: smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE
    integer(c_int32_t) :: radial_basis = RGDESC_RADIAL_GTO
    real(c_double) :: smoothing_width = 0.5_c_double
    real(c_double) :: gaussian_width = 0.3_c_double
    integer(c_int32_t) :: max_radial = 6_c_int32_t
    integer(c_int32_t) :: max_angular = 4_c_int32_t
    integer(c_int8_t) :: include_l0 = 1_c_int8_t
    integer(c_int8_t) :: off_diagonal_sqrt2 = 1_c_int8_t
    integer(c_int8_t) :: auto_scale_enabled = 0_c_int8_t
    integer(c_int8_t) :: pad0(5) = 0_c_int8_t
    real(c_double) :: center_atom_weight = 1.0_c_double
    real(c_double) :: auto_cutoff_factor = 1.35_c_double
    real(c_double) :: auto_gaussian_factor = 0.12_c_double
    real(c_double) :: auto_smoothing_factor = 0.15_c_double
    integer(c_int32_t) :: aggregation = RGDESC_AGG_SYSTEM_MEAN
    integer(c_int32_t) :: normalization = RGDESC_NORM_NONE
    type(c_ptr) :: species_vocab = c_null_ptr
    integer(c_size_t) :: n_species = 0_c_size_t
  end type rgdesc_soap_config_t

  type, bind(c) :: rgdesc_ace_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: cutoff = 4.0_c_double
    integer(c_int32_t) :: smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE
    integer(c_int32_t) :: radial_basis = RGDESC_RADIAL_GTO
    real(c_double) :: smoothing_width = 0.5_c_double
    real(c_double) :: gaussian_width = 0.35_c_double
    integer(c_int32_t) :: max_radial = 4_c_int32_t
    integer(c_int32_t) :: max_angular = 4_c_int32_t
    integer(c_int32_t) :: aggregation = RGDESC_AGG_SYSTEM_MEAN
    integer(c_int32_t) :: normalization = RGDESC_NORM_NONE
    type(c_ptr) :: species_vocab = c_null_ptr
    integer(c_size_t) :: n_species = 0_c_size_t
  end type rgdesc_ace_config_t

  type, bind(c) :: rgdesc_pair_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: eps = 1.0e-18_c_double
    real(c_double) :: alpha = 1.7_c_double
    real(c_double) :: beta = 0.01_c_double
    real(c_double) :: r_eq = 1.5_c_double
    integer(c_int8_t) :: include_moving_frozen = 1_c_int8_t
    integer(c_int8_t) :: pad0(7) = 0_c_int8_t
  end type rgdesc_pair_config_t

  type, bind(c) :: rgdesc_pair_angular_chiral_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: cutoff = 4.5_c_double
    integer(c_int32_t) :: smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE
    integer(c_int32_t) :: n_radial_bins = 12_c_int32_t
    real(c_double) :: smoothing_width = 0.5_c_double
    integer(c_int32_t) :: n_angular_bins = 8_c_int32_t
    integer(c_int8_t) :: include_chiral = 1_c_int8_t
    integer(c_int8_t) :: pad0(3) = 0_c_int8_t
  end type rgdesc_pair_angular_chiral_config_t

  type, bind(c) :: rgdesc_steinhardt_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: cutoff = 3.5_c_double
    integer(c_int32_t) :: smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE
    integer(c_int32_t) :: aggregation = RGDESC_AGG_PER_ATOM
    real(c_double) :: smoothing_width = 0.4_c_double
    real(c_double) :: norm_eps = 1.0e-16_c_double
    integer(c_int32_t) :: normalization = RGDESC_NORM_NONE
    integer(c_int8_t) :: averaged_qbar = 0_c_int8_t
    integer(c_int8_t) :: pad0(3) = 0_c_int8_t
    type(c_ptr) :: l_values = c_null_ptr
    integer(c_size_t) :: n_l_values = 0_c_size_t
  end type rgdesc_steinhardt_config_t

  type, bind(c) :: rgdesc_pullback_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: damping = 1.0e-2_c_double
    real(c_double) :: trust_radius = 0.05_c_double
    real(c_double) :: length_scale = 1.0_c_double
  end type rgdesc_pullback_config_t

  !> Result of `rgdesc_eval_sparse`. The library owns it with its arrays, whose indices start at 0.
  type, bind(c) :: rgdesc_sparse_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    integer(c_size_t) :: n_centers = 0_c_size_t
    integer(c_size_t) :: d_atom = 0_c_size_t
    integer(c_size_t) :: n_blocks = 0_c_size_t
    type(c_ptr) :: features = c_null_ptr
    type(c_ptr) :: center_indices = c_null_ptr
    type(c_ptr) :: center_species = c_null_ptr
    type(c_ptr) :: support_offsets = c_null_ptr
    type(c_ptr) :: support = c_null_ptr
    type(c_ptr) :: blocks = c_null_ptr
  end type rgdesc_sparse_t

  !> Result of a common-neighbour analysis. The library owns it with its arrays, whose indices
  !> start at 0.
  type, bind(c) :: rgdesc_cna_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    integer(c_size_t) :: n_atoms = 0_c_size_t
    integer(c_size_t) :: n_bonds = 0_c_size_t
    type(c_ptr) :: classes = c_null_ptr
    type(c_ptr) :: cutoffs = c_null_ptr
    type(c_ptr) :: offsets = c_null_ptr
    type(c_ptr) :: neighbors = c_null_ptr
    type(c_ptr) :: shifts = c_null_ptr
    type(c_ptr) :: signatures = c_null_ptr
  end type rgdesc_cna_t

  type, bind(c) :: rgdesc_align_cloud_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    integer(c_size_t) :: n_atoms = 0_c_size_t
    type(c_ptr) :: positions = c_null_ptr
    type(c_ptr) :: species = c_null_ptr
    type(c_ptr) :: masses = c_null_ptr
    type(c_ptr) :: cell = c_null_ptr
    integer(c_int8_t) :: periodic(3) = 0_c_int8_t
    integer(c_int8_t) :: pad(5) = 0_c_int8_t
  end type rgdesc_align_cloud_t

  type, bind(c) :: rgdesc_align_fit_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    integer(c_int32_t) :: center = 0_c_int32_t
    integer(c_int32_t) :: motion = 0_c_int32_t
    integer(c_int32_t) :: tie = 0_c_int32_t
    integer(c_int32_t) :: parity = 0_c_int32_t
    integer(c_int32_t) :: scale = 0_c_int32_t
    integer(c_int32_t) :: periodic = 0_c_int32_t
    integer(c_int32_t) :: summation = 0_c_int32_t
    integer(c_int32_t) :: residual = 0_c_int32_t
    integer(c_int32_t) :: solver = 0_c_int32_t
    integer(c_int32_t) :: degenerate = 0_c_int32_t
    real(c_double) :: tie_tolerance = 0.0_c_double
    real(c_double) :: rank_point = 0.0_c_double
    real(c_double) :: rank_axis = 0.0_c_double
    real(c_double) :: fixed_reference(3) = 0.0_c_double
    real(c_double) :: fixed_mobile(3) = 0.0_c_double
  end type rgdesc_align_fit_config_t

  !> `rotation` is nine doubles. `rotation(3 * row + column + 1)` is the C entry
  !> `rotation[3 * row + column]`, and a rank-2 view `rotation(column + 1, row + 1)` is the same entry.
  !> `quaternion` is the right-handed unit quaternion of `R`, or of `-R` when reflected.
  type, bind(c) :: rgdesc_align_fit_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: rotation(9) = 0.0_c_double
    real(c_double) :: quaternion(4) = 0.0_c_double
    real(c_double) :: scale = 0.0_c_double
    real(c_double) :: reference_center(3) = 0.0_c_double
    real(c_double) :: mobile_center(3) = 0.0_c_double
    real(c_double) :: translation(3) = 0.0_c_double
    real(c_double) :: rmsd = 0.0_c_double
    real(c_double) :: axis(3) = 0.0_c_double
    integer(c_int8_t) :: reflected = 0_c_int8_t
    integer(c_int8_t) :: orientation = 0_c_int8_t
    integer(c_int8_t) :: pad(6) = 0_c_int8_t
  end type rgdesc_align_fit_t

  type, bind(c) :: rgdesc_align_assign_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    integer(c_int32_t) :: method = 0_c_int32_t
    integer(c_int32_t) :: cost = 0_c_int32_t
    integer(c_int32_t) :: solver = 0_c_int32_t
    integer(c_int32_t) :: has_limit = 0_c_int32_t
    real(c_double) :: limit = 0.0_c_double
  end type rgdesc_align_assign_config_t

  type, bind(c) :: rgdesc_align_assign_out_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    type(c_ptr) :: reference_index = c_null_ptr
    type(c_ptr) :: mobile_index = c_null_ptr
    type(c_ptr) :: distances = c_null_ptr
    integer(c_size_t) :: capacity = 0_c_size_t
    integer(c_size_t) :: count = 0_c_size_t
    real(c_double) :: total = 0.0_c_double
  end type rgdesc_align_assign_out_t

  type, bind(c) :: rgdesc_align_match_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: kmax = 1.8_c_double
    real(c_double) :: accept = 0.0_c_double
    integer(c_int64_t) :: budget = 0_c_int64_t
    integer(c_int32_t) :: search = 0_c_int32_t
    integer(c_int32_t) :: anchors = 0_c_int32_t
    integer(c_int32_t) :: assignment = 1_c_int32_t
    integer(c_int32_t) :: score = 0_c_int32_t
    integer(c_int32_t) :: refine = 0_c_int32_t
    integer(c_int32_t) :: rounds = 8_c_int32_t
    integer(c_int32_t) :: guard = 0_c_int32_t
    integer(c_int32_t) :: has_accept = 0_c_int32_t
    integer(c_int32_t) :: has_budget = 0_c_int32_t
    integer(c_int32_t) :: extra_frames = 0_c_int32_t
    type(c_ptr) :: anchor_reference = c_null_ptr
    integer(c_size_t) :: n_anchor_reference = 0_c_size_t
    type(c_ptr) :: anchor_mobile = c_null_ptr
    integer(c_size_t) :: n_anchor_mobile = 0_c_size_t
    type(rgdesc_align_fit_config_t) :: fit = rgdesc_align_fit_config_t()
  end type rgdesc_align_match_config_t

  type, bind(c) :: rgdesc_align_match_out_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    type(rgdesc_align_fit_t) :: fit = rgdesc_align_fit_t()
    type(c_ptr) :: reference_index = c_null_ptr
    type(c_ptr) :: mobile_index = c_null_ptr
    type(c_ptr) :: distances = c_null_ptr
    integer(c_size_t) :: capacity = 0_c_size_t
    integer(c_size_t) :: count = 0_c_size_t
    real(c_double) :: hausdorff = 0.0_c_double
    integer(c_size_t) :: evaluated = 0_c_size_t
    integer(c_int32_t) :: source = 0_c_int32_t
    integer(c_int32_t) :: pad = 0_c_int32_t
  end type rgdesc_align_match_out_t


  interface
    function rgdesc_abi_version() bind(c, name="rgdesc_abi_version")
      import :: rgdesc_version_t
      type(rgdesc_version_t) :: rgdesc_abi_version
    end function rgdesc_abi_version

    function rgdesc_last_error() bind(c, name="rgdesc_last_error")
      import :: c_ptr
      type(c_ptr) :: rgdesc_last_error
    end function rgdesc_last_error

    function rgdesc_plan_create_soap(cfg, out_plan) bind(c, name="rgdesc_plan_create_soap")
      import :: c_int, c_ptr, rgdesc_soap_config_t
      type(rgdesc_soap_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_soap
    end function rgdesc_plan_create_soap

    function rgdesc_plan_create_ace(cfg, out_plan) bind(c, name="rgdesc_plan_create_ace")
      import :: c_int, c_ptr, rgdesc_ace_config_t
      type(rgdesc_ace_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_ace
    end function rgdesc_plan_create_ace

    function rgdesc_plan_create_invdist(cfg, out_plan) &
        bind(c, name="rgdesc_plan_create_invdist")
      import :: c_int, c_ptr, rgdesc_pair_config_t
      type(rgdesc_pair_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_invdist
    end function rgdesc_plan_create_invdist

    function rgdesc_plan_create_morse(cfg, out_plan) bind(c, name="rgdesc_plan_create_morse")
      import :: c_int, c_ptr, rgdesc_pair_config_t
      type(rgdesc_pair_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_morse
    end function rgdesc_plan_create_morse

    function rgdesc_plan_create_pair_angular_chiral(cfg, out_plan) &
        bind(c, name="rgdesc_plan_create_pair_angular_chiral")
      import :: c_int, c_ptr, rgdesc_pair_angular_chiral_config_t
      type(rgdesc_pair_angular_chiral_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_pair_angular_chiral
    end function rgdesc_plan_create_pair_angular_chiral

    function rgdesc_plan_create_steinhardt(cfg, out_plan) &
        bind(c, name="rgdesc_plan_create_steinhardt")
      import :: c_int, c_ptr, rgdesc_steinhardt_config_t
      type(rgdesc_steinhardt_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_steinhardt
    end function rgdesc_plan_create_steinhardt

    function rgdesc_plan_from_capnp(capnp_bytes, capnp_len, out_plan) bind(c, name="rgdesc_plan_from_capnp")
      import :: c_int, c_ptr, c_size_t
      type(c_ptr), value :: capnp_bytes
      integer(c_size_t), value :: capnp_len
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_from_capnp
    end function rgdesc_plan_from_capnp

    !> Without a buffer (`out_bytes` null) only the length of the message is given.
    function rgdesc_soap_config_to_capnp(cfg, out_bytes, out_cap, out_len) &
        bind(c, name="rgdesc_soap_config_to_capnp")
      import :: c_int, c_ptr, c_size_t, rgdesc_soap_config_t
      type(rgdesc_soap_config_t), intent(in) :: cfg
      type(c_ptr), value :: out_bytes
      integer(c_size_t), value :: out_cap
      integer(c_size_t), intent(out) :: out_len
      integer(c_int) :: rgdesc_soap_config_to_capnp
    end function rgdesc_soap_config_to_capnp

    subroutine rgdesc_plan_destroy(plan) bind(c, name="rgdesc_plan_destroy")
      import :: c_ptr
      type(c_ptr), value :: plan
    end subroutine rgdesc_plan_destroy

    !> 64 hexadecimal digits and the terminating null character.
    function rgdesc_plan_digest_hex(plan, out_hex) bind(c, name="rgdesc_plan_digest_hex")
      import :: c_int, c_ptr, c_char
      type(c_ptr), value :: plan
      character(kind=c_char), intent(out) :: out_hex(65)
      integer(c_int) :: rgdesc_plan_digest_hex
    end function rgdesc_plan_digest_hex

    function rgdesc_plan_dim(plan, sys, out_dim) bind(c, name="rgdesc_plan_dim")
      import :: c_int, c_ptr, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      integer(c_size_t), intent(out) :: out_dim
      integer(c_int) :: rgdesc_plan_dim
    end function rgdesc_plan_dim

    function rgdesc_eval(plan, sys, out_desc, desc_len) bind(c, name="rgdesc_eval")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(out) :: out_desc(*)
      integer(c_size_t), value :: desc_len
      integer(c_int) :: rgdesc_eval
    end function rgdesc_eval

    function rgdesc_eval_jacobian(plan, sys, out_desc, desc_len, out_jac, jac_len) &
        bind(c, name="rgdesc_eval_jacobian")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(out) :: out_desc(*)
      integer(c_size_t), value :: desc_len
      real(c_double), intent(out) :: out_jac(*)
      integer(c_size_t), value :: jac_len
      integer(c_int) :: rgdesc_eval_jacobian
    end function rgdesc_eval_jacobian

    !> Address of a `rgdesc_sparse_t`, to be released with `rgdesc_sparse_free`.
    function rgdesc_eval_sparse(plan, sys, out_sparse) bind(c, name="rgdesc_eval_sparse")
      import :: c_int, c_ptr, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      type(c_ptr), intent(out) :: out_sparse
      integer(c_int) :: rgdesc_eval_sparse
    end function rgdesc_eval_sparse

    subroutine rgdesc_sparse_free(sparse) bind(c, name="rgdesc_sparse_free")
      import :: c_ptr
      type(c_ptr), value :: sparse
    end subroutine rgdesc_sparse_free

    !> Address of a `DLManagedTensor`. Its receiver owns it and calls its deleter.
    function rgdesc_eval_dlpack(plan, sys, out_tensor) bind(c, name="rgdesc_eval_dlpack")
      import :: c_int, c_ptr, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      type(c_ptr), intent(out) :: out_tensor
      integer(c_int) :: rgdesc_eval_dlpack
    end function rgdesc_eval_dlpack

    function rgdesc_jvp(plan, sys, v_cart, v_len, out_jvp, out_len) bind(c, name="rgdesc_jvp")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: v_cart(*)
      integer(c_size_t), value :: v_len
      real(c_double), intent(out) :: out_jvp(*)
      integer(c_size_t), value :: out_len
      integer(c_int) :: rgdesc_jvp
    end function rgdesc_jvp

    function rgdesc_vjp(plan, sys, u_desc, u_len, out_vjp, out_len) bind(c, name="rgdesc_vjp")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: u_desc(*)
      integer(c_size_t), value :: u_len
      real(c_double), intent(out) :: out_vjp(*)
      integer(c_size_t), value :: out_len
      integer(c_int) :: rgdesc_vjp
    end function rgdesc_vjp

    function rgdesc_pullback(jacobian, d, n_dof, desired, weights, frozen_mask, &
        remove_translation, cfg, out_step, out_residual, out_clipped) &
        bind(c, name="rgdesc_pullback")
      import :: c_int, c_int8_t, c_ptr, c_double, c_size_t, rgdesc_pullback_config_t
      real(c_double), intent(in) :: jacobian(*)
      integer(c_size_t), value :: d
      integer(c_size_t), value :: n_dof
      real(c_double), intent(in) :: desired(*)
      type(c_ptr), value :: weights
      type(c_ptr), value :: frozen_mask
      integer(c_int8_t), value :: remove_translation
      type(rgdesc_pullback_config_t), intent(in) :: cfg
      real(c_double), intent(out) :: out_step(*)
      real(c_double), intent(out) :: out_residual
      integer(c_int8_t), intent(out) :: out_clipped
      integer(c_int) :: rgdesc_pullback
    end function rgdesc_pullback

    function rgdesc_active_atoms(per_atom_a, per_atom_b, n_atoms, d_atom, k_sigma, &
        out_mask, out_scores) bind(c, name="rgdesc_active_atoms")
      import :: c_int, c_int8_t, c_ptr, c_double, c_size_t
      real(c_double), intent(in) :: per_atom_a(*)
      type(c_ptr), value :: per_atom_b
      integer(c_size_t), value :: n_atoms
      integer(c_size_t), value :: d_atom
      real(c_double), value :: k_sigma
      integer(c_int8_t), intent(out) :: out_mask(*)
      type(c_ptr), value :: out_scores
      integer(c_int) :: rgdesc_active_atoms
    end function rgdesc_active_atoms

    ! Exact Second-Order Differentiation & Levi-Civita Pullback Geometry

    function rgdesc_supports_second_order(plan) &
        bind(c, name="rgdesc_supports_second_order")
      import :: c_int, c_ptr
      type(c_ptr), value :: plan
      integer(c_int) :: rgdesc_supports_second_order
    end function rgdesc_supports_second_order

    function rgdesc_directional_second_derivative(plan, sys, u, v, n_dof, out, &
        out_len) bind(c, name="rgdesc_directional_second_derivative")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: u(*)
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: out(*)
      integer(c_size_t), value :: out_len
      integer(c_int) :: rgdesc_directional_second_derivative
    end function rgdesc_directional_second_derivative

    function rgdesc_weighted_hessian_vec(plan, sys, w, w_len, v, n_dof, out, &
        out_len) bind(c, name="rgdesc_weighted_hessian_vec")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: w(*)
      integer(c_size_t), value :: w_len
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: out(*)
      integer(c_size_t), value :: out_len
      integer(c_int) :: rgdesc_weighted_hessian_vec
    end function rgdesc_weighted_hessian_vec

    function rgdesc_pullback_metric_create(plan, sys, weights, weights_len, &
        frozen_mask, n_dof, remove_translation, damping, status_out) &
        bind(c, name="rgdesc_pullback_metric_create")
      import :: c_int, c_int8_t, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      type(c_ptr), value :: weights
      integer(c_size_t), value :: weights_len
      type(c_ptr), value :: frozen_mask
      integer(c_size_t), value :: n_dof
      integer(c_int8_t), value :: remove_translation
      real(c_double), value :: damping
      integer(c_int), intent(out) :: status_out
      type(c_ptr) :: rgdesc_pullback_metric_create
    end function rgdesc_pullback_metric_create

    subroutine rgdesc_pullback_metric_free(metric) &
        bind(c, name="rgdesc_pullback_metric_free")
      import :: c_ptr
      type(c_ptr), value :: metric
    end subroutine rgdesc_pullback_metric_free

    function rgdesc_pullback_metric_eff_damping(metric) &
        bind(c, name="rgdesc_pullback_metric_eff_damping")
      import :: c_ptr, c_double
      type(c_ptr), value :: metric
      real(c_double) :: rgdesc_pullback_metric_eff_damping
    end function rgdesc_pullback_metric_eff_damping

    function rgdesc_pullback_metric_oas_rho(metric) &
        bind(c, name="rgdesc_pullback_metric_oas_rho")
      import :: c_ptr, c_double
      type(c_ptr), value :: metric
      real(c_double) :: rgdesc_pullback_metric_oas_rho
    end function rgdesc_pullback_metric_oas_rho

    function rgdesc_oas_sample_count(active_rows, n_atoms, n_frozen, periodic) &
        bind(c, name="rgdesc_oas_sample_count")
      import :: c_int8_t, c_size_t
      integer(c_size_t), value :: active_rows
      integer(c_size_t), value :: n_atoms
      integer(c_size_t), value :: n_frozen
      integer(c_int8_t), value :: periodic
      integer(c_size_t) :: rgdesc_oas_sample_count
    end function rgdesc_oas_sample_count

    function rgdesc_pullback_metric_trace_gram(metric) &
        bind(c, name="rgdesc_pullback_metric_trace_gram")
      import :: c_ptr, c_double
      type(c_ptr), value :: metric
      real(c_double) :: rgdesc_pullback_metric_trace_gram
    end function rgdesc_pullback_metric_trace_gram

    function rgdesc_pullback_metric_free_dim(metric) &
        bind(c, name="rgdesc_pullback_metric_free_dim")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: metric
      integer(c_size_t) :: rgdesc_pullback_metric_free_dim
    end function rgdesc_pullback_metric_free_dim

    function rgdesc_pullback_metric_n_dof(metric) &
        bind(c, name="rgdesc_pullback_metric_n_dof")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: metric
      integer(c_size_t) :: rgdesc_pullback_metric_n_dof
    end function rgdesc_pullback_metric_n_dof

    function rgdesc_pullback_metric_inner(metric, u, v, n_dof, inner_out) &
        bind(c, name="rgdesc_pullback_metric_inner")
      import :: c_int, c_ptr, c_double, c_size_t
      type(c_ptr), value :: metric
      real(c_double), intent(in) :: u(*)
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: inner_out
      integer(c_int) :: rgdesc_pullback_metric_inner
    end function rgdesc_pullback_metric_inner

    function rgdesc_pullback_metric_norm(metric, v, n_dof, norm_out) &
        bind(c, name="rgdesc_pullback_metric_norm")
      import :: c_int, c_ptr, c_double, c_size_t
      type(c_ptr), value :: metric
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: norm_out
      integer(c_int) :: rgdesc_pullback_metric_norm
    end function rgdesc_pullback_metric_norm

    function rgdesc_pullback_metric_riemannian_gradient(metric, euc_grad, &
        n_dof, rgrad_out) &
        bind(c, name="rgdesc_pullback_metric_riemannian_gradient")
      import :: c_int, c_ptr, c_double, c_size_t
      type(c_ptr), value :: metric
      real(c_double), intent(in) :: euc_grad(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: rgrad_out(*)
      integer(c_int) :: rgdesc_pullback_metric_riemannian_gradient
    end function rgdesc_pullback_metric_riemannian_gradient

    function rgdesc_pullback_metric_christoffel(metric, plan, sys, u, v, &
        n_dof, gamma_out) bind(c, name="rgdesc_pullback_metric_christoffel")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: u(*)
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: gamma_out(*)
      integer(c_int) :: rgdesc_pullback_metric_christoffel
    end function rgdesc_pullback_metric_christoffel

    function rgdesc_pullback_metric_geodesic_retract(metric, plan, sys, v, &
        n_dof, step_out, kappa_normal_out, accel_ratio_out) &
        bind(c, name="rgdesc_pullback_metric_geodesic_retract")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: step_out(*)
      type(c_ptr), value :: kappa_normal_out
      type(c_ptr), value :: accel_ratio_out
      integer(c_int) :: rgdesc_pullback_metric_geodesic_retract
    end function rgdesc_pullback_metric_geodesic_retract

    function rgdesc_pullback_metric_parallel_transport(metric, plan, sys, v, &
        w, n_dof, out) &
        bind(c, name="rgdesc_pullback_metric_parallel_transport")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: v(*)
      real(c_double), intent(in) :: w(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: out(*)
      integer(c_int) :: rgdesc_pullback_metric_parallel_transport
    end function rgdesc_pullback_metric_parallel_transport

    function rgdesc_pullback_metric_riemannian_hvp(metric, plan, sys, &
        euc_grad, euc_hvp, v, n_dof, rhvp_out) &
        bind(c, name="rgdesc_pullback_metric_riemannian_hvp")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: euc_grad(*)
      real(c_double), intent(in) :: euc_hvp(*)
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: rhvp_out(*)
      integer(c_int) :: rgdesc_pullback_metric_riemannian_hvp
    end function rgdesc_pullback_metric_riemannian_hvp

    function rgdesc_pullback_metric_normal_curvature(metric, plan, sys, v, &
        n_dof, kappa_normal_out, curvature_radius_out, accel_ratio_out) &
        bind(c, name="rgdesc_pullback_metric_normal_curvature")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      type(c_ptr), value :: kappa_normal_out
      type(c_ptr), value :: curvature_radius_out
      type(c_ptr), value :: accel_ratio_out
      integer(c_int) :: rgdesc_pullback_metric_normal_curvature
    end function rgdesc_pullback_metric_normal_curvature

    function rgdesc_pullback_metric_sectional_curvature(metric, plan, sys, u, &
        v, n_dof, k_out, riemann_out, area_sq_out) &
        bind(c, name="rgdesc_pullback_metric_sectional_curvature")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: u(*)
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      type(c_ptr), value :: k_out
      type(c_ptr), value :: riemann_out
      type(c_ptr), value :: area_sq_out
      integer(c_int) :: rgdesc_pullback_metric_sectional_curvature
    end function rgdesc_pullback_metric_sectional_curvature

    function rgdesc_pullback_metric_curvature_adaptive_retract(metric, plan, &
        sys, v, n_dof, step_out, step_scale_out, clipped_out, &
        kappa_normal_out, curvature_radius_out) &
        bind(c, name="rgdesc_pullback_metric_curvature_adaptive_retract")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: v(*)
      integer(c_size_t), value :: n_dof
      real(c_double), intent(out) :: step_out(*)
      type(c_ptr), value :: step_scale_out
      type(c_ptr), value :: clipped_out
      type(c_ptr), value :: kappa_normal_out
      type(c_ptr), value :: curvature_radius_out
      integer(c_int) :: rgdesc_pullback_metric_curvature_adaptive_retract
    end function rgdesc_pullback_metric_curvature_adaptive_retract

    function rgdesc_pullback_metric_ricci_curvature(metric, plan, sys, u, &
        n_dof, ricci_uu_out, normalized_ricci_out, mean_curvature_norm_out) &
        bind(c, name="rgdesc_pullback_metric_ricci_curvature")
      import :: c_int, c_ptr, c_double, c_size_t, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), intent(in) :: u(*)
      integer(c_size_t), value :: n_dof
      type(c_ptr), value :: ricci_uu_out
      type(c_ptr), value :: normalized_ricci_out
      type(c_ptr), value :: mean_curvature_norm_out
      integer(c_int) :: rgdesc_pullback_metric_ricci_curvature
    end function rgdesc_pullback_metric_ricci_curvature

    function rgdesc_pullback_metric_scalar_curvature(metric, plan, sys, &
        scalar_curvature_out, mean_curvature_norm_out, frobenius_ii_sq_out, &
        mean_sectional_curvature_out) &
        bind(c, name="rgdesc_pullback_metric_scalar_curvature")
      import :: c_int, c_ptr, rgdesc_system_t
      type(c_ptr), value :: metric
      type(c_ptr), value :: plan
      type(rgdesc_system_t), intent(in) :: sys
      type(c_ptr), value :: scalar_curvature_out
      type(c_ptr), value :: mean_curvature_norm_out
      type(c_ptr), value :: frobenius_ii_sq_out
      type(c_ptr), value :: mean_sectional_curvature_out
      integer(c_int) :: rgdesc_pullback_metric_scalar_curvature
    end function rgdesc_pullback_metric_scalar_curvature

    ! Structure of crystals and clusters

    !> Address of a `rgdesc_cna_t`, to be released with `rgdesc_cna_free`.
    function rgdesc_structure_cna(sys, cutoff, out_cna) bind(c, name="rgdesc_structure_cna")
      import :: c_double, c_int, c_ptr, rgdesc_system_t
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), value :: cutoff
      type(c_ptr), intent(out) :: out_cna
      integer(c_int) :: rgdesc_structure_cna
    end function rgdesc_structure_cna

    !> Address of a `rgdesc_cna_t`, to be released with `rgdesc_cna_free`.
    function rgdesc_structure_adaptive_cna(sys, out_cna) &
        bind(c, name="rgdesc_structure_adaptive_cna")
      import :: c_int, c_ptr, rgdesc_system_t
      type(rgdesc_system_t), intent(in) :: sys
      type(c_ptr), intent(out) :: out_cna
      integer(c_int) :: rgdesc_structure_adaptive_cna
    end function rgdesc_structure_adaptive_cna

    subroutine rgdesc_cna_free(cna) bind(c, name="rgdesc_cna_free")
      import :: c_ptr
      type(c_ptr), value :: cna
    end subroutine rgdesc_cna_free

    !> Every array has one entry for each atom, and `out_quaternions` four of them.
    function rgdesc_structure_ptm(sys, rmsd_max, out_classes, out_rmsd, out_quaternions, &
        out_nearest_distances) bind(c, name="rgdesc_structure_ptm")
      import :: c_double, c_int, c_int32_t, rgdesc_system_t
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), value :: rmsd_max
      integer(c_int32_t), intent(out) :: out_classes(*)
      real(c_double), intent(out) :: out_rmsd(*)
      real(c_double), intent(out) :: out_quaternions(*)
      real(c_double), intent(out) :: out_nearest_distances(*)
      integer(c_int) :: rgdesc_structure_ptm
    end function rgdesc_structure_ptm

    !> `out_atoms` has three entries for each atom.
    function rgdesc_structure_rings(sys, cutoff, out_counts, out_atoms) &
        bind(c, name="rgdesc_structure_rings")
      import :: c_double, c_int, c_int32_t, c_size_t, rgdesc_system_t
      type(rgdesc_system_t), intent(in) :: sys
      real(c_double), value :: cutoff
      integer(c_size_t), intent(out) :: out_counts(3)
      integer(c_int32_t), intent(out) :: out_atoms(*)
      integer(c_int) :: rgdesc_structure_rings
    end function rgdesc_structure_rings

    !> Improper parity with translation-only motion returns the invalid-configuration status.
    !> The message names `Motion::Rigid`. With a cell, translate names `Periodic::Rotate`.
    function rgdesc_align_fit(reference, mobile, config, out) bind(c, name="rgdesc_align_fit")
      import :: c_int, c_ptr, rgdesc_align_cloud_t, rgdesc_align_fit_t
      type(rgdesc_align_cloud_t), intent(in) :: reference
      type(rgdesc_align_cloud_t), intent(in) :: mobile
      type(c_ptr), value :: config
      type(rgdesc_align_fit_t), intent(out) :: out
      integer(c_int) :: rgdesc_align_fit
    end function rgdesc_align_fit

    function rgdesc_align_apply(fit, mobile, n_atoms, out) bind(c, name="rgdesc_align_apply")
      import :: c_double, c_int, c_size_t, rgdesc_align_fit_t
      type(rgdesc_align_fit_t), intent(in) :: fit
      real(c_double), intent(in) :: mobile(*)
      integer(c_size_t), value :: n_atoms
      real(c_double), intent(out) :: out(*)
      integer(c_int) :: rgdesc_align_apply
    end function rgdesc_align_apply

    function rgdesc_align_rmsd(reference, mobile, config, mode, out) bind(c, name="rgdesc_align_rmsd")
      import :: c_double, c_int, c_int32_t, c_ptr, rgdesc_align_cloud_t
      type(rgdesc_align_cloud_t), intent(in) :: reference
      type(rgdesc_align_cloud_t), intent(in) :: mobile
      type(c_ptr), value :: config
      integer(c_int32_t), value :: mode
      real(c_double), intent(out) :: out
      integer(c_int) :: rgdesc_align_rmsd
    end function rgdesc_align_rmsd

    function rgdesc_align_fit_batch(reference, frames, n_frames, config, out) &
        bind(c, name="rgdesc_align_fit_batch")
      import :: c_double, c_int, c_ptr, c_size_t, rgdesc_align_cloud_t
      type(rgdesc_align_cloud_t), intent(in) :: reference
      real(c_double), intent(in) :: frames(*)
      integer(c_size_t), value :: n_frames
      type(c_ptr), value :: config
      type(c_ptr), value :: out
      integer(c_int) :: rgdesc_align_fit_batch
    end function rgdesc_align_fit_batch

    !> Row-major buffer. Entry `i * n_frames + j` is `out(i * n_frames + j + 1)`.
    !> The matrix is symmetric, so a column-major rank-2 view has the same entries.
    function rgdesc_align_rmsd_matrix(frames, n_frames, n_atoms, config, mode, out) &
        bind(c, name="rgdesc_align_rmsd_matrix")
      import :: c_double, c_int, c_int32_t, c_ptr, c_size_t
      real(c_double), intent(in) :: frames(*)
      integer(c_size_t), value :: n_frames
      integer(c_size_t), value :: n_atoms
      type(c_ptr), value :: config
      integer(c_int32_t), value :: mode
      real(c_double), intent(out) :: out(*)
      integer(c_int) :: rgdesc_align_rmsd_matrix
    end function rgdesc_align_rmsd_matrix

    function rgdesc_align_assign(reference, mobile, config, out) bind(c, name="rgdesc_align_assign")
      import :: c_int, c_ptr, rgdesc_align_cloud_t
      type(rgdesc_align_cloud_t), intent(in) :: reference
      type(rgdesc_align_cloud_t), intent(in) :: mobile
      type(c_ptr), value :: config
      type(c_ptr), value :: out
      integer(c_int) :: rgdesc_align_assign
    end function rgdesc_align_assign

    function rgdesc_align_identical(reference, mobile, tolerance, rule, out) &
        bind(c, name="rgdesc_align_identical")
      import :: c_double, c_int, c_int8_t, c_int32_t, rgdesc_align_cloud_t
      type(rgdesc_align_cloud_t), intent(in) :: reference
      type(rgdesc_align_cloud_t), intent(in) :: mobile
      real(c_double), value :: tolerance
      integer(c_int32_t), value :: rule
      integer(c_int8_t), intent(out) :: out
      integer(c_int) :: rgdesc_align_identical
    end function rgdesc_align_identical

    function rgdesc_align_match(reference, mobile, config, out) bind(c, name="rgdesc_align_match")
      import :: c_int, c_ptr, rgdesc_align_cloud_t
      type(rgdesc_align_cloud_t), intent(in) :: reference
      type(rgdesc_align_cloud_t), intent(in) :: mobile
      type(c_ptr), value :: config
      type(c_ptr), value :: out
      integer(c_int) :: rgdesc_align_match
    end function rgdesc_align_match

  end interface
end module rgdesc_ffi
