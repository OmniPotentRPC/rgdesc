!> How atoms, weights and masks reach the C library: sections with a stride give
!> the numbers of the packed arrays, and arrays of the wrong size are refused.
program test_systems
  use, intrinsic :: iso_c_binding
  use rgdesc
  implicit none

  integer, parameter :: n_atoms = 4, n_dof = 3 * n_atoms
  real(c_double), parameter :: positions(3, n_atoms) = reshape([ &
      0.0_c_double, 0.0_c_double, 0.0_c_double, &
      1.35_c_double, 0.12_c_double, -0.08_c_double, &
      -0.45_c_double, 1.38_c_double, 0.31_c_double, &
      0.28_c_double, -0.52_c_double, 1.44_c_double], [3, n_atoms])
  integer(c_int32_t), parameter :: species(n_atoms) = &
      [6_c_int32_t, 7_c_int32_t, 1_c_int32_t, 1_c_int32_t]
  integer(c_int32_t), target :: vocabulary(3) = [1_c_int32_t, 6_c_int32_t, 7_c_int32_t]
  type(rgdesc_plan) :: soap, morse

  call make_plans()
  call sections_give_the_packed_values()
  call reversed_sections_give_the_packed_values()
  call species_are_optional()
  call wrong_sizes_are_refused()
  call soap%destroy()
  call morse%destroy()
  print *, "rgdesc Fortran array arguments PASSED"

contains

  subroutine check(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message
    if (.not. condition) then
      print *, "FAIL: ", message
      error stop "test_systems failed"
    end if
  end subroutine check

  !> The same numbers bit for bit. A NaN on either side counts as a difference.
  subroutine check_identical(actual, expected, message)
    real(c_double), intent(in) :: actual(:), expected(:)
    character(len=*), intent(in) :: message
    call check(size(actual) == size(expected), message // ", number of values")
    call check(all(abs(actual - expected) <= 0.0_c_double), message)
  end subroutine check_identical

  subroutine make_plans()
    type(rgdesc_soap_config_t) :: soap_cfg
    type(rgdesc_pair_config_t) :: pair_cfg
    integer(c_int) :: status

    soap_cfg%gaussian_width = 0.35_c_double
    soap_cfg%max_radial = 3_c_int32_t
    soap_cfg%max_angular = 2_c_int32_t
    soap_cfg%species_vocab = c_loc(vocabulary)
    soap_cfg%n_species = size(vocabulary, kind=c_size_t)
    call soap%init_soap(soap_cfg, status)
    call check(status == RGDESC_OK, "init_soap")
    call morse%init_morse(pair_cfg, status)
    call check(status == RGDESC_OK, "init_morse")
  end subroutine make_plans

  !> Every result that depends on the atoms, one after the other.
  subroutine evaluate_all(plan, x, z, weights, frozen, values)
    type(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: x(:, :)
    integer(c_int32_t), intent(in) :: z(:)
    real(c_double), intent(in) :: weights(:)
    integer(c_int8_t), intent(in) :: frozen(:)
    real(c_double), allocatable, intent(out) :: values(:)
    type(rgdesc_pullback_metric) :: metric
    real(c_double), allocatable :: vec(:), jac(:, :)
    real(c_double) :: u(n_dof), v(n_dof), gradient(n_dof), hessian_v(n_dof), s(4)
    logical :: clipped
    integer(c_int) :: status
    integer :: i

    u = [(sin(0.7_c_double * real(i, c_double)), i=1, n_dof)]
    v = [(cos(1.1_c_double * real(i, c_double)), i=1, n_dof)]
    gradient = [(sin(0.3_c_double * real(i * i, c_double)), i=1, n_dof)]
    hessian_v = 2.0_c_double * v - 0.1_c_double * u

    i = plan%dim(x, size(x, 2), z, status)
    call check(status == RGDESC_OK, "dim")
    values = [real(i, c_double)]
    call plan%eval(x, vec, status, z)
    call check(status == RGDESC_OK, "eval")
    values = [values, vec]
    call plan%eval_jacobian(x, vec, jac, status, z)
    call check(status == RGDESC_OK, "eval_jacobian")
    values = [values, vec, reshape(jac, [size(jac)])]
    call plan%jvp(x, v, vec, status, z)
    call check(status == RGDESC_OK, "jvp")
    values = [values, vec]
    call plan%vjp(x, weights, vec, status, z)
    call check(status == RGDESC_OK, "vjp")
    values = [values, vec]
    call plan%directional_second_derivative(x, u, v, vec, status, z)
    call check(status == RGDESC_OK, "directional_second_derivative")
    values = [values, vec]
    call plan%weighted_hessian_vec(x, weights, v, vec, status, z)
    call check(status == RGDESC_OK, "weighted_hessian_vec")
    values = [values, vec]

    call metric%init(plan, x, status, atomic_numbers=z, damping=0.25_c_double, &
        weights=weights, frozen_mask=frozen)
    call check(status == RGDESC_OK, "metric init")
    values = [values, metric%trace_gram(), real(metric%free_dim(), c_double)]
    call metric%christoffel(plan, x, u, v, vec, status, z)
    call check(status == RGDESC_OK, "christoffel")
    values = [values, vec]
    call metric%geodesic_retract(plan, x, v, vec, s(1), s(2), status, z)
    call check(status == RGDESC_OK, "geodesic_retract")
    values = [values, vec, s(1:2)]
    call metric%curvature_adaptive_retract(plan, x, v, vec, s(1), clipped, s(2), s(3), &
        status, z)
    call check(status == RGDESC_OK, "curvature_adaptive_retract")
    values = [values, vec, s(1:3), merge(1.0_c_double, 0.0_c_double, clipped)]
    call metric%parallel_transport(plan, x, u, v, vec, status, z)
    call check(status == RGDESC_OK, "parallel_transport")
    values = [values, vec]
    call metric%riemannian_hvp(plan, x, gradient, hessian_v, v, vec, status, z)
    call check(status == RGDESC_OK, "riemannian_hvp")
    values = [values, vec]
    call metric%normal_curvature(plan, x, v, s(1), s(2), s(3), status, z)
    call check(status == RGDESC_OK, "normal_curvature")
    values = [values, s(1:3)]
    call metric%sectional_curvature(plan, x, u, v, s(1), s(2), s(3), status, z)
    call check(status == RGDESC_OK, "sectional_curvature")
    values = [values, s(1:3)]
    call metric%ricci_curvature(plan, x, u, s(1), s(2), s(3), status, z)
    call check(status == RGDESC_OK, "ricci_curvature")
    values = [values, s(1:3)]
    call metric%scalar_curvature(plan, x, s(1), s(2), s(3), s(4), status, z)
    call check(status == RGDESC_OK, "scalar_curvature")
    values = [values, s]
  end subroutine evaluate_all

  !> The gaps hold atoms far away, another species, other weights and no frozen
  !> coordinate, so a read that ignores the stride changes the results.
  subroutine sections_give_the_packed_values()
    real(c_double) :: wide(6, 2 * n_atoms)
    integer(c_int32_t) :: wide_species(2 * n_atoms)
    integer(c_int8_t) :: frozen(n_dof), wide_frozen(2 * n_dof)
    real(c_double), allocatable :: weights(:), wide_weights(:), packed(:), strided(:)
    integer(c_int) :: status
    integer :: d, i

    d = soap%dim(positions, n_atoms, species, status)
    call check(status == RGDESC_OK .and. d > 0, "dim of the packed system")
    allocate(weights(d), wide_weights(3 * d))
    weights = [(1.0_c_double + 0.5_c_double * sin(real(i, c_double)), i=1, d)]
    frozen = 0_c_int8_t
    frozen([3, 7]) = 1_c_int8_t

    wide = 7.0e3_c_double
    wide(1:5:2, 2::2) = positions
    wide_species = 7_c_int32_t
    wide_species(2::2) = species
    wide_weights = 4.0_c_double
    wide_weights(::3) = weights
    wide_frozen = 0_c_int8_t
    wide_frozen(::2) = frozen

    call evaluate_all(soap, positions, species, weights, frozen, packed)
    call evaluate_all(soap, wide(1:5:2, 2::2), wide_species(2::2), wide_weights(::3), &
        wide_frozen(::2), strided)
    call check_identical(strided, packed, "sections with a stride")
  end subroutine sections_give_the_packed_values

  subroutine reversed_sections_give_the_packed_values()
    real(c_double) :: reversed(3, n_atoms)
    integer(c_int32_t) :: reversed_species(n_atoms)
    real(c_double), allocatable :: from_copy(:), from_section(:)
    integer(c_int) :: status

    reversed = positions(:, n_atoms:1:-1)
    reversed_species = species(n_atoms:1:-1)
    call soap%eval(reversed, from_copy, status, reversed_species)
    call check(status == RGDESC_OK, "eval of the reversed copy")
    call soap%eval(positions(:, n_atoms:1:-1), from_section, status, species(n_atoms:1:-1))
    call check(status == RGDESC_OK, "eval of the reversed section")
    call check_identical(from_section, from_copy, "sections with a negative stride")
  end subroutine reversed_sections_give_the_packed_values

  subroutine species_are_optional()
    real(c_double) :: wide(3, 2 * n_atoms)
    real(c_double), allocatable :: absent(:), strided(:), no_species(:)
    integer(c_int) :: status

    wide = 7.0e3_c_double
    wide(:, ::2) = positions
    call morse%eval(positions, absent, status)
    call check(status == RGDESC_OK, "eval without species")
    call morse%eval(wide(:, ::2), strided, status)
    call check(status == RGDESC_OK, "eval of a section without species")
    call check_identical(strided, absent, "section without species")
    call morse%eval(positions, no_species, status, species(1:0))
    call check(status == RGDESC_OK, "eval with an empty list of species")
    call check_identical(no_species, absent, "empty list of species")
    call check(morse%dim(positions, n_atoms, status=status) == size(absent) .and. &
        status == RGDESC_OK, "dim without species")
  end subroutine species_are_optional

  subroutine wrong_sizes_are_refused()
    type(rgdesc_plan) :: no_plan
    type(rgdesc_pullback_metric) :: metric
    type(rgdesc_pullback_config_t) :: cfg
    real(c_double), allocatable :: desc(:), jac(:, :), step(:)
    real(c_double) :: residual
    logical :: clipped
    integer(c_int) :: status

    call soap%eval(positions(1:2, :), desc, status, species)
    call check(status == RGDESC_ERR_DIM_MISMATCH, "two coordinates per atom")
    call check(.not. allocated(desc), "no descriptor after an error")
    call soap%eval(positions, desc, status, species(1:3))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "one species too few")
    call soap%eval(positions, desc, status, [species, 6_c_int32_t])
    call check(status == RGDESC_ERR_DIM_MISMATCH, "one species too many")
    call metric%init(soap, positions, status, atomic_numbers=species(1:3))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "metric with one species too few")
    call check(metric%n_dof() == 0, "no metric after an error")

    call check(no_plan%dim(positions, n_atoms, species, status) == 0, "dim without a plan")
    call check(status == RGDESC_ERR_NULL, "status without a plan")

    call soap%eval_jacobian(positions, desc, jac, status, species)
    call check(status == RGDESC_OK, "eval_jacobian")
    call rgdesc_solve_pullback(jac, desc(2:), cfg, step, residual, clipped, status)
    call check(status == RGDESC_ERR_DIM_MISMATCH, "desired change of the wrong length")
    call check(.not. allocated(step) .and. .not. clipped, "no step after an error")
  end subroutine wrong_sizes_are_refused

end program test_systems
