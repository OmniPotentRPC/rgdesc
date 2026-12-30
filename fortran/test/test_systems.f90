!> Atoms, cells, weights and masks on their way to the C library, and the results that come back:
!> sections with a stride give the numbers of the packed arrays, a cell repeats the atoms along
!> its vectors, and arrays that do not fit together are refused.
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
  real(c_double), parameter :: box(3) = [4.2_c_double, 3.9_c_double, 4.6_c_double]
  !> Lattice vectors in the columns. The rows are other vectors.
  real(c_double), parameter :: triclinic(3, 3) = reshape([ &
      3.9_c_double, 0.4_c_double, 1.1_c_double, &
      -0.8_c_double, 4.1_c_double, 0.6_c_double, &
      0.3_c_double, -0.5_c_double, 4.6_c_double], [3, 3])
  logical, parameter :: third_is_frozen(n_atoms) = [.true., .true., .false., .true.]
  type(rgdesc_soap_config_t) :: soap_cfg
  type(rgdesc_plan) :: soap, per_atom, morse

  call make_plans()
  call systems_give_the_values_of_bare_positions()
  call sections_give_the_packed_values()
  call reversed_sections_give_the_packed_values()
  call species_are_optional()
  call a_cell_repeats_the_atoms()
  call a_cell_has_two_forms()
  call frozen_atoms_have_no_derivatives()
  call sparse_blocks_fill_the_dense_jacobian()
  call sparse_environments_of_other_systems()
  call the_mirror_image_has_the_other_chiral_moment()
  call plans_travel_as_messages()
  call errors_have_a_text()
  call active_atoms_stand_out()
  call the_step_solves_the_weighted_normal_equations()
  call wrong_sizes_are_refused()
  call systems_that_do_not_fit_are_refused()
  call soap%destroy()
  call per_atom%destroy()
  call morse%destroy()
  print *, "rgdesc Fortran systems PASSED"

contains

  subroutine check(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message
    if (.not. condition) then
      print *, "FAIL: ", message
      error stop "test_systems failed"
    end if
  end subroutine check

  !> Every pair of numbers differs by at most `tolerance`. A NaN on either side fails.
  subroutine check_close(actual, expected, tolerance, message)
    real(c_double), intent(in) :: actual(:), expected(:), tolerance
    character(len=*), intent(in) :: message
    call check(size(actual) == size(expected), message // ", number of values")
    if (.not. all(abs(actual - expected) <= tolerance)) then
      print *, "largest difference", maxval(abs(actual - expected)), "allowed", tolerance
      call check(.false., message)
    end if
  end subroutine check_close

  !> The same numbers bit for bit.
  subroutine check_identical(actual, expected, message)
    real(c_double), intent(in) :: actual(:), expected(:)
    character(len=*), intent(in) :: message
    call check_close(actual, expected, 0.0_c_double, message)
  end subroutine check_identical

  subroutine make_plans()
    type(rgdesc_soap_config_t) :: per_atom_cfg
    type(rgdesc_pair_config_t) :: pair_cfg
    integer(c_int) :: status

    soap_cfg%gaussian_width = 0.35_c_double
    soap_cfg%max_radial = 3_c_int32_t
    soap_cfg%max_angular = 2_c_int32_t
    soap_cfg%species_vocab = c_loc(vocabulary)
    soap_cfg%n_species = size(vocabulary, kind=c_size_t)
    call soap%init_soap(soap_cfg, status)
    call check(status == RGDESC_OK, "init_soap")
    per_atom_cfg = soap_cfg
    per_atom_cfg%aggregation = RGDESC_AGG_PER_ATOM
    call per_atom%init_soap(per_atom_cfg, status)
    call check(status == RGDESC_OK, "init_soap per atom")
    call morse%init_morse(pair_cfg, status)
    call check(status == RGDESC_OK, "init_morse")
  end subroutine make_plans

  function feature_weights(d) result(weights)
    integer, intent(in) :: d
    real(c_double) :: weights(d)
    integer :: i
    weights = [(1.0_c_double + 0.5_c_double * sin(real(i, c_double)), i=1, d)]
  end function feature_weights

  !> Two tangent vectors, a gradient and the product of a Hessian with the second vector.
  subroutine make_vectors(n, u, v, gradient, hessian_v)
    integer, intent(in) :: n
    real(c_double), allocatable, intent(out) :: u(:), v(:), gradient(:), hessian_v(:)
    integer :: i

    u = [(sin(0.7_c_double * real(i, c_double)), i=1, n)]
    v = [(cos(1.1_c_double * real(i, c_double)), i=1, n)]
    gradient = [(sin(0.3_c_double * real(i * i, c_double)), i=1, n)]
    hessian_v = 2.0_c_double * v - 0.1_c_double * u
  end subroutine make_vectors

  !> Every result that depends on the atoms, one after the other.
  subroutine evaluate_system(plan, system, weights, frozen, values)
    type(rgdesc_plan), intent(in) :: plan
    type(rgdesc_system), intent(in) :: system
    real(c_double), intent(in) :: weights(:)
    integer(c_int8_t), intent(in) :: frozen(:)
    real(c_double), allocatable, intent(out) :: values(:)
    type(rgdesc_pullback_metric) :: metric
    real(c_double), allocatable :: u(:), v(:), gradient(:), hessian_v(:), vec(:), jac(:, :)
    real(c_double) :: s(4)
    logical :: clipped
    integer(c_int) :: status
    integer :: d

    call make_vectors(system%n_dof(), u, v, gradient, hessian_v)
    d = plan%dim(system, status)
    call check(status == RGDESC_OK, "dim of a system")
    values = [real(d, c_double)]
    call plan%eval(system, vec, status)
    call check(status == RGDESC_OK, "eval of a system")
    values = [values, vec]
    call plan%eval_jacobian(system, vec, jac, status)
    call check(status == RGDESC_OK, "eval_jacobian of a system")
    values = [values, vec, reshape(jac, [size(jac)])]
    call plan%jvp(system, v, vec, status)
    call check(status == RGDESC_OK, "jvp of a system")
    values = [values, vec]
    call plan%vjp(system, weights, vec, status)
    call check(status == RGDESC_OK, "vjp of a system")
    values = [values, vec]
    call plan%directional_second_derivative(system, u, v, vec, status)
    call check(status == RGDESC_OK, "directional_second_derivative of a system")
    values = [values, vec]
    call plan%weighted_hessian_vec(system, weights, v, vec, status)
    call check(status == RGDESC_OK, "weighted_hessian_vec of a system")
    values = [values, vec]

    call metric%init(plan, system, status, damping=0.25_c_double, weights=weights, &
        frozen_mask=frozen)
    call check(status == RGDESC_OK, "metric of a system")
    values = [values, metric%trace_gram(), real(metric%free_dim(), c_double)]
    call metric%christoffel(plan, system, u, v, vec, status)
    call check(status == RGDESC_OK, "christoffel of a system")
    values = [values, vec]
    call metric%geodesic_retract(plan, system, v, vec, s(1), s(2), status)
    call check(status == RGDESC_OK, "geodesic_retract of a system")
    values = [values, vec, s(1:2)]
    call metric%curvature_adaptive_retract(plan, system, v, vec, s(1), clipped, s(2), s(3), &
        status)
    call check(status == RGDESC_OK, "curvature_adaptive_retract of a system")
    values = [values, vec, s(1:3), merge(1.0_c_double, 0.0_c_double, clipped)]
    call metric%parallel_transport(plan, system, u, v, vec, status)
    call check(status == RGDESC_OK, "parallel_transport of a system")
    values = [values, vec]
    call metric%riemannian_hvp(plan, system, gradient, hessian_v, v, vec, status)
    call check(status == RGDESC_OK, "riemannian_hvp of a system")
    values = [values, vec]
    call metric%normal_curvature(plan, system, v, s(1), s(2), s(3), status)
    call check(status == RGDESC_OK, "normal_curvature of a system")
    values = [values, s(1:3)]
    call metric%sectional_curvature(plan, system, u, v, s(1), s(2), s(3), status)
    call check(status == RGDESC_OK, "sectional_curvature of a system")
    values = [values, s(1:3)]
    call metric%ricci_curvature(plan, system, u, s(1), s(2), s(3), status)
    call check(status == RGDESC_OK, "ricci_curvature of a system")
    values = [values, s(1:3)]
    call metric%scalar_curvature(plan, system, s(1), s(2), s(3), s(4), status)
    call check(status == RGDESC_OK, "scalar_curvature of a system")
    values = [values, s]
  end subroutine evaluate_system

  !> The results of `evaluate_system` for bare positions, in the same order.
  subroutine evaluate_positions(plan, x, z, weights, frozen, values)
    type(rgdesc_plan), intent(in) :: plan
    real(c_double), intent(in) :: x(:, :)
    integer(c_int32_t), intent(in) :: z(:)
    real(c_double), intent(in) :: weights(:)
    integer(c_int8_t), intent(in) :: frozen(:)
    real(c_double), allocatable, intent(out) :: values(:)
    type(rgdesc_pullback_metric) :: metric
    real(c_double), allocatable :: u(:), v(:), gradient(:), hessian_v(:), vec(:), jac(:, :)
    real(c_double) :: s(4)
    logical :: clipped
    integer(c_int) :: status
    integer :: d

    call make_vectors(3 * size(x, 2), u, v, gradient, hessian_v)
    d = plan%dim(x, size(x, 2), z, status)
    call check(status == RGDESC_OK, "dim")
    values = [real(d, c_double)]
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
  end subroutine evaluate_positions

  subroutine systems_give_the_values_of_bare_positions()
    type(rgdesc_system) :: system
    real(c_double), allocatable :: weights(:), from_system(:), from_positions(:)
    integer(c_int8_t) :: frozen(n_dof)
    integer(c_int) :: status

    call system%init(positions, status, species)
    call check(status == RGDESC_OK, "init of a system in free space")
    call check(system%n_atoms() == n_atoms .and. system%n_moving() == n_atoms .and. &
        system%n_dof() == n_dof, "sizes of a system in free space")
    weights = feature_weights(soap%dim(system, status))
    frozen = 0_c_int8_t
    frozen(5) = 1_c_int8_t
    call evaluate_system(soap, system, weights, frozen, from_system)
    call evaluate_positions(soap, positions, species, weights, frozen, from_positions)
    call check_identical(from_system, from_positions, "a system in free space")
  end subroutine systems_give_the_values_of_bare_positions

  !> The gaps hold atoms far away, another species, other weights and no frozen
  !> coordinate, so a read that ignores the stride changes the results.
  subroutine sections_give_the_packed_values()
    real(c_double) :: wide(6, 2 * n_atoms), wide_cell(5, 6)
    integer(c_int32_t) :: wide_species(2 * n_atoms)
    integer(c_int8_t) :: frozen(n_dof), wide_frozen(2 * n_dof)
    logical :: wide_moving(2 * n_atoms), wide_periodic(6)
    type(rgdesc_system) :: packed_system, strided_system
    real(c_double), allocatable :: weights(:), wide_weights(:), packed(:), strided(:)
    integer(c_int) :: status
    integer :: d

    d = soap%dim(positions, n_atoms, species, status)
    call check(status == RGDESC_OK .and. d > 0, "dim of the packed system")
    allocate(wide_weights(3 * d))
    weights = feature_weights(d)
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

    call evaluate_positions(soap, positions, species, weights, frozen, packed)
    call evaluate_positions(soap, wide(1:5:2, 2::2), wide_species(2::2), wide_weights(::3), &
        wide_frozen(::2), strided)
    call check_identical(strided, packed, "sections with a stride")

    wide_cell = 50.0_c_double
    wide_cell(::2, ::2) = triclinic
    wide_moving = .true.
    wide_moving(::2) = third_is_frozen
    wide_periodic = .false.
    wide_periodic(::2) = .true.
    call packed_system%init(positions, status, species, cell_vectors=triclinic, &
        moving=third_is_frozen)
    call check(status == RGDESC_OK, "init with packed arrays")
    call strided_system%init(wide(1:5:2, 2::2), status, wide_species(2::2), &
        cell_vectors=wide_cell(::2, ::2), periodic=wide_periodic(::2), moving=wide_moving(::2))
    call check(status == RGDESC_OK, "init with sections")
    call evaluate_system(soap, packed_system, weights, frozen(:9), packed)
    call evaluate_system(soap, strided_system, weights, frozen(:9), strided)
    call check_identical(strided, packed, "a cell from sections with a stride")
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

  subroutine a_cell_repeats_the_atoms()
    logical, parameter :: everywhere(3) = .true., slab(3) = [.true., .false., .true.]
    type(rgdesc_system) :: system
    integer(c_int) :: status

    call system%init(positions, status, species, cell_lengths=box, moving=third_is_frozen)
    call check(status == RGDESC_OK, "init with an orthorhombic cell")
    call check_periods(system, diagonal(box), everywhere, "orthorhombic cell")
    call system%init(positions, status, species, cell_vectors=triclinic, moving=third_is_frozen)
    call check(status == RGDESC_OK, "init with a triclinic cell")
    call check_periods(system, triclinic, everywhere, "triclinic cell")
    call system%init(positions, status, species, cell_lengths=box, periodic=slab, &
        moving=third_is_frozen)
    call check(status == RGDESC_OK, "init with an orthorhombic slab")
    call check_periods(system, diagonal(box), slab, "orthorhombic slab")
    call system%init(positions, status, species, cell_vectors=triclinic, periodic=slab, &
        moving=third_is_frozen)
    call check(status == RGDESC_OK, "init with a triclinic slab")
    call check_periods(system, triclinic, slab, "triclinic slab")
  end subroutine a_cell_repeats_the_atoms

  pure function diagonal(lengths) result(matrix)
    real(c_double), intent(in) :: lengths(3)
    real(c_double) :: matrix(3, 3)
    integer :: k
    matrix = 0.0_c_double
    do k = 1, 3
      matrix(k, k) = lengths(k)
    end do
  end function diagonal

  !> No result changes when an atom moves by a periodic lattice vector, and all of them together
  !> do when it moves by an open one.
  subroutine check_periods(system, vectors, periodic, label)
    type(rgdesc_system), intent(inout) :: system
    real(c_double), intent(in) :: vectors(3, 3)
    logical, intent(in) :: periodic(3)
    character(len=*), intent(in) :: label
    ! The moved coordinates carry rounding errors of 4e-16, and the curvatures divide by the
    ! damping of 0.25 up to three times.
    real(c_double), parameter :: tolerance = 1.0e-11_c_double
    real(c_double) :: moved(3, n_atoms)
    real(c_double), allocatable :: weights(:), reference(:), values(:), scale(:)
    integer(c_int8_t) :: frozen(9)
    integer(c_int) :: status
    integer :: k

    call check(system%n_moving() == 3 .and. system%n_dof() == 9, label // ", moving atoms")
    weights = feature_weights(soap%dim(system, status))
    frozen = 0_c_int8_t
    frozen(4) = 1_c_int8_t
    call evaluate_system(soap, system, weights, frozen, reference)
    allocate(scale(size(reference)))
    scale(:) = 1.0_c_double + abs(reference)
    do k = 1, 3
      moved = positions
      moved(:, k + 1) = moved(:, k + 1) + vectors(:, k)
      call system%set_positions(moved, status)
      call check(status == RGDESC_OK, label // ", set_positions")
      call evaluate_system(soap, system, weights, frozen, values)
      if (periodic(k)) then
        call check_close(values / scale, reference / scale, tolerance, &
            label // ", an atom moved by a period")
      else
        call check(maxval(abs(values - reference) / scale) > 1.0e-3_c_double, &
            label // ", an atom moved along an open direction")
      end if
    end do
  end subroutine check_periods

  !> The lengths of an orthorhombic cell mean the same as its vectors, and a cell beyond the
  !> cutoff the same as none.
  subroutine a_cell_has_two_forms()
    real(c_double), parameter :: wide_box(3) = 60.0_c_double
    type(rgdesc_system) :: system
    real(c_double), allocatable :: from_lengths(:), from_vectors(:), free(:), wide(:)
    integer(c_int) :: status

    call system%init(positions, status, species, cell_lengths=box)
    call soap%eval(system, from_lengths, status)
    call check(status == RGDESC_OK, "eval with the lengths of a cell")
    call system%init(positions, status, species, cell_vectors=diagonal(box))
    call soap%eval(system, from_vectors, status)
    call check(status == RGDESC_OK, "eval with the vectors of a cell")
    call check_close(from_lengths, from_vectors, 1.0e-13_c_double, "two forms of a cell")

    call system%init(positions, status, species)
    call soap%eval(system, free, status)
    call check(status == RGDESC_OK, "eval in free space")
    call check(maxval(abs(from_lengths - free)) > 1.0e-3_c_double, "periodic images count")
    call system%init(positions, status, species, cell_lengths=wide_box)
    call soap%eval(system, wide, status)
    call check(status == RGDESC_OK, "eval in a wide cell")
    call check_close(wide, free, 1.0e-13_c_double, "a cell beyond the cutoff")
  end subroutine a_cell_has_two_forms

  !> The Jacobian has the rows of the moving atoms, in their order.
  subroutine frozen_atoms_have_no_derivatives()
    integer, parameter :: rows(9) = [1, 2, 3, 4, 5, 6, 10, 11, 12]
    type(rgdesc_system) :: all_move, one_rests
    real(c_double), allocatable :: desc(:), desc_rest(:), full(:, :), part(:, :)
    integer(c_int) :: status

    call all_move%init(positions, status, species, cell_vectors=triclinic)
    call soap%eval_jacobian(all_move, desc, full, status)
    call check(status == RGDESC_OK, "Jacobian of all atoms")
    call one_rests%init(positions, status, species, cell_vectors=triclinic, &
        moving=third_is_frozen)
    call soap%eval_jacobian(one_rests, desc_rest, part, status)
    call check(status == RGDESC_OK, "Jacobian of the moving atoms")
    call check(all(shape(part) == [9, size(desc)]), "shape for the moving atoms")
    call check_identical(desc_rest, desc, "features with a frozen atom")
    call check_close(reshape(part, [size(part)]), reshape(full(rows, :), [size(part)]), &
        1.0e-13_c_double, "rows of the moving atoms")
  end subroutine frozen_atoms_have_no_derivatives

  !> The last atom has no neighbour, so most of its derivatives are zero and have no block.
  subroutine sparse_blocks_fill_the_dense_jacobian()
    integer, parameter :: n = n_atoms + 1
    real(c_double), parameter :: x(3, n) = reshape([positions, &
        9.0_c_double, 8.0_c_double, 7.0_c_double], [3, n])
    integer(c_int32_t), parameter :: z(n) = [species, 7_c_int32_t]
    type(rgdesc_system) :: system
    type(rgdesc_sparse_environments) :: sparse
    real(c_double), allocatable :: desc(:), jac(:, :), filled(:, :)
    integer(c_int) :: status
    integer :: c, b, xyz, d, row, i

    call system%init(x, status, z, moving=[third_is_frozen, .true.])
    call per_atom%eval_jacobian(system, desc, jac, status)
    call check(status == RGDESC_OK, "dense Jacobian of the atoms")
    ! The aggregation of the plan has no influence on the environments.
    call soap%eval_sparse(system, sparse, status)
    call check(status == RGDESC_OK, "eval_sparse")

    d = size(desc) / n
    call check(all(shape(sparse%features) == [d, n]), "shape of the features")
    call check(all(shape(sparse%blocks) == [d, 3, size(sparse%support)]), "shape of the blocks")
    call check(all(sparse%center_indices == [(i, i=1, n)]), "atoms of the centres")
    call check(all(sparse%center_species == z), "species of the centres")
    call check(size(sparse%support_offsets) == n + 1, "number of offsets")
    call check(sparse%support_offsets(1) == 1 .and. &
        sparse%support_offsets(n + 1) == size(sparse%support) + 1, "first and last offset")
    call check(size(sparse%support) < n * system%n_moving(), "blocks of the neighbours only")
    call check_close(reshape(sparse%features, [size(desc)]), desc, 1.0e-13_c_double, &
        "features of the atoms")

    allocate(filled, mold=jac)
    filled = 0.0_c_double
    do c = 1, n
      do b = sparse%support_offsets(c), sparse%support_offsets(c + 1) - 1
        do xyz = 1, 3
          row = 3 * (sparse%support(b) - 1) + xyz
          filled(row, (c - 1) * d + 1:c * d) = sparse%blocks(:, xyz, b)
        end do
      end do
    end do
    call check_close(reshape(filled, [size(jac)]), reshape(jac, [size(jac)]), &
        1.0e-13_c_double, "derivatives of the atoms")
  end subroutine sparse_blocks_fill_the_dense_jacobian

  subroutine sparse_environments_of_other_systems()
    type(rgdesc_soap_config_t) :: cfg
    type(rgdesc_plan) :: any_species
    type(rgdesc_system) :: system
    type(rgdesc_sparse_environments) :: from_system, sparse
    integer(c_int) :: status

    call system%init(positions, status, species)
    call soap%eval_sparse(system, from_system, status)
    call soap%eval_sparse(positions, sparse, status, species)
    call check(status == RGDESC_OK, "eval_sparse of bare positions")
    call check(all(sparse%support == from_system%support), "support of bare positions")
    call check_identical(reshape(sparse%blocks, [size(sparse%blocks)]), &
        reshape(from_system%blocks, [size(from_system%blocks)]), "blocks of bare positions")

    call morse%eval_sparse(system, sparse, status)
    call check(status == RGDESC_ERR_INVALID_CONFIG, "a plan without sparse environments")
    call check(.not. allocated(sparse%features) .and. .not. allocated(sparse%support), &
        "no environments after an error")

    cfg%max_radial = 3_c_int32_t
    cfg%max_angular = 2_c_int32_t
    call any_species%init_soap(cfg, status)
    call check(status == RGDESC_OK, "a plan without a vocabulary")
    call any_species%eval_sparse(positions, sparse, status)
    call check(status == RGDESC_OK, "eval_sparse without species")
    call check(all(sparse%center_species == 0_c_int32_t), "no species at the centres")
    call any_species%eval_sparse(positions(:, 1:0), sparse, status)
    call check(status == RGDESC_OK, "eval_sparse without atoms")
    call check(size(sparse%features, 2) == 0 .and. size(sparse%blocks, 3) == 0 .and. &
        size(sparse%center_indices) == 0 .and. size(sparse%center_species) == 0 .and. &
        size(sparse%support) == 0, "nothing without atoms")
    call check(all(sparse%support_offsets == [1]), "one offset without atoms")
  end subroutine sparse_environments_of_other_systems

  subroutine the_mirror_image_has_the_other_chiral_moment()
    type(rgdesc_pair_angular_chiral_config_t) :: cfg
    type(rgdesc_plan) :: plan
    real(c_double), allocatable :: values(:), mirrored(:)
    real(c_double) :: mirror(3, n_atoms)
    integer(c_int) :: status

    cfg%n_radial_bins = 6_c_int32_t
    cfg%n_angular_bins = 4_c_int32_t
    call plan%init_pair_angular_chiral(cfg, status)
    call check(status == RGDESC_OK, "init_pair_angular_chiral")
    mirror = positions
    mirror(1, :) = -mirror(1, :)
    call plan%eval(positions, values, status)
    call check(status == RGDESC_OK, "eval of the pair, angular and chiral features")
    call plan%eval(mirror, mirrored, status)
    call check(status == RGDESC_OK, "eval of the mirror image")
    call check(size(values) == 11, "6 radial, 4 angular and 1 chiral feature")
    call check(abs(values(11)) > 1.0e-3_c_double, "chiral moment")
    values(11) = -values(11)
    call check_close(mirrored, values, 1.0e-14_c_double, "mirror image")
    cfg%n_radial_bins = 0_c_int32_t
    call plan%init_pair_angular_chiral(cfg, status)
    call check(status == RGDESC_ERR_INVALID_CONFIG, "no radial bin")
  end subroutine the_mirror_image_has_the_other_chiral_moment

  subroutine plans_travel_as_messages()
    type(rgdesc_plan) :: copy
    integer(c_int8_t), allocatable :: message(:)
    real(c_double), allocatable :: original_values(:), copied_values(:)
    integer(c_int) :: status

    call check(len_trim(copy%digest_hex()) == 0, "digest without a plan")
    call rgdesc_soap_to_capnp(soap_cfg, message, status)
    call check(status == RGDESC_OK .and. size(message) > 0, "message of a configuration")
    call copy%init_from_capnp(message, status)
    call check(status == RGDESC_OK, "plan from a message")
    call check(verify(copy%digest_hex(), "0123456789abcdef") == 0, "64 hexadecimal digits")
    call check(copy%digest_hex() == soap%digest_hex(), "digest of the copy")
    call check(per_atom%digest_hex() /= soap%digest_hex(), "digest of another plan")
    call soap%eval(positions, original_values, status, species)
    call copy%eval(positions, copied_values, status, species)
    call check(status == RGDESC_OK, "eval with the copy")
    call check_identical(copied_values, original_values, "values of the copy")

    call copy%init_from_capnp(message(:size(message) / 2), status)
    call check(status /= RGDESC_OK, "half a message")
    call check(len_trim(copy%digest_hex()) == 0, "no plan from half a message")
    call copy%init_from_capnp(message(1:0), status)
    call check(status /= RGDESC_OK, "a message without bytes")
  end subroutine plans_travel_as_messages

  subroutine errors_have_a_text()
    type(rgdesc_soap_config_t) :: cfg
    type(rgdesc_plan) :: plan
    character(len=:), allocatable :: text
    integer(c_int) :: status

    cfg = soap_cfg
    cfg%cutoff = -1.0_c_double
    call plan%init_soap(cfg, status)
    text = rgdesc_error_message()
    call check(status == RGDESC_ERR_INVALID_CONFIG, "a negative cutoff")
    call check(index(text, "cutoff") > 0, "text about the cutoff")
    call plan%init_soap(soap_cfg, status)
    text = rgdesc_error_message()
    call check(status == RGDESC_OK, "a cutoff above zero")
    call check(len(text) == 0, "no text after a success")
  end subroutine errors_have_a_text

  !> One atom differs from the others in both configurations, and another one changes between them.
  subroutine active_atoms_stand_out()
    integer, parameter :: n = 21, d = 4, unlike = 3, moved = 6
    real(c_double) :: before(d, n), after(d, n), wide(2 * d, 2 * n)
    logical, allocatable :: active(:)
    real(c_double), allocatable :: scores(:)
    integer(c_int) :: status
    integer :: i, k

    before = reshape([((sin(real(3 * k + 5 * i, c_double)) * 1.0e-3_c_double + real(k, c_double), &
        k=1, d), i=1, n)], [d, n])
    before(1, unlike) = before(1, unlike) + 2.0_c_double
    after = before
    after(2, moved) = after(2, moved) + 1.0_c_double

    call rgdesc_find_active_atoms(after, 5.0_c_double, active, status, scores=scores)
    call check(status == RGDESC_OK, "active atoms of one configuration")
    call check(size(active) == n, "one answer for each atom")
    call check(all(active .eqv. [(any(i == [unlike, moved]), i=1, n)]), "the atoms that stand out")
    call check(size(scores) == n .and. maxloc(scores, dim=1) == unlike, "the largest score")

    ! The rows of the gaps stand out themselves.
    wide = reshape([(real(i, c_double), i=1, size(wide))], shape(wide))
    wide(::2, ::2) = before
    call rgdesc_find_active_atoms(after, 5.0_c_double, active, status, &
        per_atom_b=wide(::2, ::2))
    call check(status == RGDESC_OK, "active atoms between two configurations")
    call check(all(active .eqv. [(i == moved, i=1, n)]), "the atom that changed")

    call rgdesc_find_active_atoms(after, 5.0_c_double, active, status, per_atom_b=before(:, 2:))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "configurations of different sizes")
    call check(.not. allocated(active), "no active atoms after an error")
    call rgdesc_find_active_atoms(after(:, 1:0), 5.0_c_double, active, status, scores=scores)
    call check(status == RGDESC_OK .and. size(active) == 0 .and. size(scores) == 0, &
        "active atoms of nothing")
  end subroutine active_atoms_stand_out

  !> For the coordinates that move, `J W J^T step + damping * step = J W desired` with the
  !> transposed Jacobian `J` of `eval_jacobian`.
  subroutine the_step_solves_the_weighted_normal_equations()
    type(rgdesc_pullback_config_t) :: cfg
    real(c_double), allocatable :: desc(:), jac(:, :), desired(:), weights(:), step(:)
    real(c_double), allocatable :: feature_residual(:)
    real(c_double) :: residual, weighted, rest(n_dof)
    integer(c_int8_t) :: frozen(n_dof)
    logical :: clipped, moves(n_dof)
    integer(c_int) :: status
    integer :: axis, i

    call soap%eval_jacobian(positions, desc, jac, status, species)
    call check(status == RGDESC_OK, "Jacobian for the step")
    weights = feature_weights(size(desc))
    desired = 1.0e-2_c_double * [(cos(real(i, c_double)), i=1, size(desc))]
    frozen = 0_c_int8_t
    frozen([2, 9]) = 1_c_int8_t
    moves = frozen == 0_c_int8_t
    cfg%trust_radius = 1.0e3_c_double

    call rgdesc_solve_pullback(jac, desired, cfg, step, residual, clipped, status, &
        weights=weights, frozen_mask=frozen, remove_translation=.false.)
    call check(status == RGDESC_OK .and. .not. clipped, "step with weights")
    call check(all(abs(step([2, 9])) <= 0.0_c_double), "frozen coordinates rest")
    call check(size(step) == n_dof, "one step component per coordinate")
    allocate(feature_residual(size(desc)))
    feature_residual(:) = matmul(step, jac) - desired
    weighted = sqrt(sum(weights * feature_residual**2))
    call check(abs(residual - weighted) <= 1.0e-13_c_double, "weighted residual of the step")
    rest = matmul(jac, weights * feature_residual) + cfg%damping * step
    call check(maxval(abs(rest), mask=moves) <= 1.0e-14_c_double, "normal equations of the step")
    call check(maxval(abs(step)) > 1.0e-4_c_double, "a step to speak of")
    ! No feature changes when all atoms move together, so only the frozen coordinate y of the
    ! first atom gives the others a common displacement along y.
    call check(abs(sum(step(2::3))) > 1.0e-6_c_double, "a common displacement along y")

    ! Without a common displacement the equations hold up to one force along each axis.
    call rgdesc_solve_pullback(jac, desired, cfg, step, residual, clipped, status, &
        weights=weights, frozen_mask=frozen)
    call check(status == RGDESC_OK .and. .not. clipped, "step without a common displacement")
    call check(all(abs(step([2, 9])) <= 0.0_c_double), "frozen coordinates still rest")
    rest = matmul(jac, weights * (matmul(step, jac) - desired)) + cfg%damping * step
    do axis = 1, 3
      call check(abs(sum(step(axis::3))) <= 1.0e-15_c_double, "no common displacement by default")
      call check(maxval(rest(axis::3), mask=moves(axis::3)) &
          - minval(rest(axis::3), mask=moves(axis::3)) <= 1.0e-14_c_double, "one force along an axis")
    end do

    call rgdesc_solve_pullback(jac, desired, cfg, step, residual, clipped, status)
    call check(status == RGDESC_OK .and. .not. clipped, "step without options")
    rest = matmul(jac, matmul(step, jac) - desired) + cfg%damping * step
    call check(maxval(abs(rest)) <= 1.0e-14_c_double, "normal equations without weights")

    call rgdesc_solve_pullback(jac, desired, cfg, step, residual, clipped, status, &
        weights=weights(2:))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "one weight too few")
    call rgdesc_solve_pullback(jac, desired, cfg, step, residual, clipped, status, &
        frozen_mask=frozen(2:))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "one coordinate too few")
    call check(.not. allocated(step), "no step after an error")
  end subroutine the_step_solves_the_weighted_normal_equations

  subroutine wrong_sizes_are_refused()
    type(rgdesc_plan) :: no_plan
    type(rgdesc_pullback_metric) :: metric
    type(rgdesc_pullback_config_t) :: cfg
    real(c_double), allocatable :: desc(:), jac(:, :), step(:), vec(:)
    real(c_double) :: residual, vector(n_dof)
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

    vector = 1.0_c_double
    call metric%christoffel(soap, positions, vector, vector, vec, status, species)
    call check(status == RGDESC_ERR_NULL, "christoffel without a metric")
    call metric%init(soap, positions, status, atomic_numbers=species)
    call check(status == RGDESC_OK, "metric with all species")
    call metric%christoffel(soap, positions, vector, vector(2:), vec, status, species)
    call check(status == RGDESC_ERR_DIM_MISMATCH, "tangent vectors of different sizes")
    call metric%christoffel(soap, positions, vector, vector, vec, status, species(1:3))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "christoffel with one species too few")
    call check(.not. allocated(vec), "no vector after an error")
  end subroutine wrong_sizes_are_refused

  subroutine systems_that_do_not_fit_are_refused()
    type(rgdesc_system) :: system
    real(c_double), allocatable :: desc(:), values(:)
    integer(c_int) :: status

    call check(soap%dim(system, status) == 0 .and. status == RGDESC_ERR_NULL, &
        "a system without init")
    call system%set_positions(positions, status)
    call check(status == RGDESC_ERR_NULL, "set_positions without init")

    call system%init(positions(1:2, :), status, species)
    call check(status == RGDESC_ERR_DIM_MISMATCH, "a system with two coordinates per atom")
    call system%init(positions, status, species(1:3))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "a system with one species too few")
    call system%init(positions, status, species, moving=third_is_frozen(1:3))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "one moving atom too few")
    call system%init(positions, status, species, cell_lengths=box(1:2))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "two lengths of a cell")
    call system%init(positions, status, species, cell_vectors=triclinic(:, 1:2))
    call check(status == RGDESC_ERR_DIM_MISMATCH, "two vectors of a cell")
    call system%init(positions, status, species, cell_lengths=box, periodic=[.true., .true.])
    call check(status == RGDESC_ERR_DIM_MISMATCH, "two directions")
    call soap%eval(system, desc, status)
    call check(status == RGDESC_ERR_DIM_MISMATCH .and. .not. allocated(desc), &
        "eval reports the status of init")

    call system%init(positions, status, species, cell_lengths=box, cell_vectors=triclinic)
    call check(status == RGDESC_ERR_INVALID_GEOMETRY, "two cells")
    call system%init(positions, status, species, periodic=[.false., .true., .false.])
    call check(status == RGDESC_ERR_INVALID_GEOMETRY, "periodic without a cell")
    call check(system%n_atoms() == 0 .and. system%n_dof() == 0, "no atoms after an error")
    call system%init(positions, status, species, periodic=[.false., .false., .false.])
    call check(status == RGDESC_OK, "open in every direction without a cell")

    call soap%eval(system, desc, status)
    call check(status == RGDESC_OK, "eval before the atoms move")
    call system%set_positions(positions(:, 1:3), status)
    call check(status == RGDESC_ERR_DIM_MISMATCH, "positions of three atoms")
    call soap%eval(system, values, status)
    call check(status == RGDESC_OK, "eval after a refused move")
    call check_identical(values, desc, "the atoms are where they were")
  end subroutine systems_that_do_not_fit_are_refused

end program test_systems
