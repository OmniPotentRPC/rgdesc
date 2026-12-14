!> Low-level ISO_C_BINDING interface to `include/rgdesc.h` (ABI v1.0).
module rgdesc_ffi
  use, intrinsic :: iso_c_binding
  implicit none
  public

  integer(c_int32_t), parameter :: RGDESC_ABI_MAJOR = 1_c_int32_t
  integer(c_int32_t), parameter :: RGDESC_ABI_MINOR = 0_c_int32_t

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

  type, bind(c) :: rgdesc_pullback_config_t
    type(rgdesc_version_t) :: version = rgdesc_version_t(RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR)
    integer(c_int64_t) :: flags = 0_c_int64_t
    real(c_double) :: damping = 1.0e-2_c_double
    real(c_double) :: trust_radius = 0.05_c_double
    real(c_double) :: length_scale = 1.0_c_double
  end type rgdesc_pullback_config_t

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

    function rgdesc_plan_create_morse(cfg, out_plan) bind(c, name="rgdesc_plan_create_morse")
      import :: c_int, c_ptr, rgdesc_pair_config_t
      type(rgdesc_pair_config_t), intent(in) :: cfg
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_create_morse
    end function rgdesc_plan_create_morse

    function rgdesc_plan_from_capnp(capnp_bytes, capnp_len, out_plan) bind(c, name="rgdesc_plan_from_capnp")
      import :: c_int, c_ptr, c_size_t
      type(c_ptr), value :: capnp_bytes
      integer(c_size_t), value :: capnp_len
      type(c_ptr), intent(out) :: out_plan
      integer(c_int) :: rgdesc_plan_from_capnp
    end function rgdesc_plan_from_capnp

    subroutine rgdesc_plan_destroy(plan) bind(c, name="rgdesc_plan_destroy")
      import :: c_ptr
      type(c_ptr), value :: plan
    end subroutine rgdesc_plan_destroy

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
  end interface
end module rgdesc_ffi
