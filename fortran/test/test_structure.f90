!> The structure of a crystal and of clusters on its way from the C library: indices that start at
!> 1, images of the neighbours, bytes without a sign, and arrays without elements.
program test_structure
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan, ieee_quiet_nan, ieee_value
  use rgdesc
  implicit none

  !> A hexagonal close-packed crystal with the nearest distance 1 and two atoms in its cell. The
  !> lattice vectors are in the columns.
  real(c_double), parameter :: positions(3, 2) = reshape([ &
      0.0_c_double, 0.0_c_double, 0.0_c_double, &
      0.0_c_double, sqrt(1.0_c_double / 3.0_c_double), sqrt(2.0_c_double / 3.0_c_double)], [3, 2])
  real(c_double), parameter :: vectors(3, 3) = reshape([ &
      1.0_c_double, 0.0_c_double, 0.0_c_double, &
      -0.5_c_double, sqrt(0.75_c_double), 0.0_c_double, &
      0.0_c_double, 0.0_c_double, sqrt(8.0_c_double / 3.0_c_double)], [3, 3])
  real(c_double), parameter :: rounding = 1.0e-12_c_double
  type(rgdesc_system) :: crystal
  integer(c_int) :: init_status

  call crystal%init(positions, init_status, cell_vectors=vectors)
  call check(init_status == RGDESC_OK, "crystal")
  call bonds_connect_the_images_of_the_atoms()
  call signatures_have_no_sign()
  call templates_are_turned_to_the_atoms()
  call lonely_atoms_have_no_structure()
  call rings_are_counted_in_a_cluster()
  call a_system_without_atoms_has_no_bonds()
  call errors_leave_no_result()
  print *, "rgdesc Fortran structure PASSED"

contains

  subroutine check(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message
    if (.not. condition) then
      print *, "FAIL: ", message
      error stop "test_structure failed"
    end if
  end subroutine check

  subroutine bonds_connect_the_images_of_the_atoms()
    type(rgdesc_common_neighbors) :: analysis
    integer(c_int) :: status

    call rgdesc_common_neighbor_analysis(crystal, 1.2_c_double, analysis, status)
    call check(status == RGDESC_OK, "one cutoff")
    call check_bonds(analysis, 1.2_c_double)
    call rgdesc_adaptive_common_neighbor_analysis(crystal, analysis, status)
    call check(status == RGDESC_OK, "a cutoff for each atom")
    ! Half way between the first and the second shell.
    call check_bonds(analysis, 0.5_c_double * (1.0_c_double + sqrt(2.0_c_double)))
  end subroutine bonds_connect_the_images_of_the_atoms

  !> Every atom has twelve bonds of length 1, half of them with each signature.
  subroutine check_bonds(analysis, cutoff)
    type(rgdesc_common_neighbors), intent(in) :: analysis
    real(c_double), intent(in) :: cutoff
    real(c_double) :: bond(3)
    integer :: i, b, first, last

    call check(size(analysis%classes) == 2, "number of classes")
    call check(all(analysis%classes == RGDESC_STRUCTURE_HCP), "classes")
    call check(all(abs(analysis%cutoffs - cutoff) < rounding), "cutoffs")
    call check(all(analysis%offsets == [1, 13, 25]), "offsets")
    call check(all(shape(analysis%shifts) == [3, 24]), "number of shifts")
    call check(all(shape(analysis%signatures) == [3, 24]), "number of signatures")
    do i = 1, 2
      first = analysis%offsets(i)
      last = analysis%offsets(i + 1) - 1
      do b = first, last
        bond = positions(:, analysis%neighbors(b)) + matmul(vectors, analysis%shifts(:, b)) &
            - positions(:, i)
        call check(abs(norm2(bond) - 1.0_c_double) < rounding, "length of a bond")
      end do
      call check(all(analysis%signatures(1, first:last) == 4), "common neighbours")
      call check(all(analysis%signatures(2, first:last) == 2), "bonds between them")
      call check(count(analysis%signatures(3, first:last) == 1) == 6, "separate bonds")
      call check(count(analysis%signatures(3, first:last) == 2) == 6, "bonds in a chain")
    end do
  end subroutine check_bonds

  !> All of 131 atoms are bonded to each other, so a bond has 129 common neighbours, which is a
  !> negative number in a signed byte, and more bonds between them than a byte can count.
  subroutine signatures_have_no_sign()
    integer, parameter :: n = 131
    type(rgdesc_system) :: cluster
    type(rgdesc_common_neighbors) :: analysis
    real(c_double) :: line(3, n)
    integer(c_int) :: status
    integer :: i

    line = 0.0_c_double
    line(1, :) = [(0.01_c_double * real(i, c_double), i=1, n)]
    call cluster%init(line, status)
    call rgdesc_common_neighbor_analysis(cluster, 2.0_c_double, analysis, status)
    call check(status == RGDESC_OK, "large neighbourhood")
    call check(size(analysis%neighbors) == n * (n - 1), "all pairs are bonded")
    call check(all(analysis%signatures(1, :) == n - 2), "more than 127 common neighbours")
    call check(all(analysis%signatures(2, :) == 255), "largest number of a signature")
    call check(all(analysis%signatures(3, :) == 0), "chain of more than 12 bonds")
  end subroutine signatures_have_no_sign

  subroutine templates_are_turned_to_the_atoms()
    type(rgdesc_template_matches) :: matches
    integer(c_int) :: status

    call rgdesc_polyhedral_template_matching(crystal, 0.1_c_double, matches, status)
    call check(status == RGDESC_OK, "template matching")
    call check(size(matches%classes) == 2, "number of matches")
    call check(all(matches%classes == RGDESC_STRUCTURE_HCP), "classes of the templates")
    call check(all(matches%rmsd < rounding), "deviations")
    call check(all(abs(matches%nearest_distances - 1.0_c_double) < rounding), "nearest distances")
    ! The neighbours of the two atoms are turned by 60 degrees about z against each other.
    associate (q => matches%quaternions)
      call check(all(shape(q) == [4, 2]), "shape of the quaternions")
      call check(all(abs(q(2:3, :)) < rounding), "axes")
      call check(all(abs(norm2(q, 1) - 1.0_c_double) < rounding), "unit quaternions")
      call check(abs(sum(q(1, :)) - 1.0_c_double - sqrt(0.75_c_double)) < rounding, "angles")
    end associate
  end subroutine templates_are_turned_to_the_atoms

  subroutine lonely_atoms_have_no_structure()
    type(rgdesc_system) :: pair
    type(rgdesc_common_neighbors) :: analysis
    type(rgdesc_template_matches) :: matches
    integer(c_int) :: status

    call pair%init(positions, status)
    call rgdesc_polyhedral_template_matching(pair, 0.1_c_double, matches, status)
    call check(status == RGDESC_OK, "templates for two atoms")
    call check(all(matches%classes == RGDESC_STRUCTURE_OTHER), "class of two atoms")
    call check(.not. any(ieee_is_finite(matches%rmsd)), "deviation of two atoms")
    call check(all(ieee_is_nan(matches%nearest_distances)), "nearest distance of two atoms")
    call rgdesc_adaptive_common_neighbor_analysis(pair, analysis, status)
    call check(status == RGDESC_OK, "bonds of two atoms")
    call check(all(analysis%offsets == 1) .and. size(analysis%neighbors) == 0, "no bond")
    call check(size(analysis%shifts) == 0 .and. size(analysis%signatures) == 0, "arrays of no bond")
    call check(.not. any(analysis%cutoffs > 0.0_c_double), "cutoff of two atoms")
  end subroutine lonely_atoms_have_no_structure

  !> Two triangles share the edge of the atoms 1 and 3, and a square is far away from them.
  subroutine rings_are_counted_in_a_cluster()
    real(c_double), parameter :: planar(2, 8) = reshape([ &
        0.0_c_double, 0.0_c_double, 1.0_c_double, 0.0_c_double, &
        0.5_c_double, 0.8_c_double, -0.5_c_double, 0.8_c_double, &
        9.0_c_double, 0.0_c_double, 10.0_c_double, 0.0_c_double, &
        10.0_c_double, 1.0_c_double, 9.0_c_double, 1.0_c_double], [2, 8])
    type(rgdesc_system) :: cluster
    real(c_double) :: points(3, 8)
    integer :: counts(3)
    integer, allocatable :: atoms(:, :)
    integer(c_int) :: status

    points = 0.0_c_double
    points(:2, :) = planar
    call cluster%init(points, status)
    call rgdesc_ring_census(cluster, 1.2_c_double, counts, atoms, status)
    call check(status == RGDESC_OK, "ring census")
    call check(all(counts == [2, 1, 0]), "number of rings")
    call check(all(shape(atoms) == [3, 8]), "shape of the rings of each atom")
    call check(all(atoms(1, :) == [2, 1, 2, 1, 0, 0, 0, 0]), "triangles of each atom")
    call check(all(atoms(2, :) == [0, 0, 0, 0, 1, 1, 1, 1]), "squares of each atom")
    call check(all(atoms(3, :) == 0), "pentagons of each atom")
  end subroutine rings_are_counted_in_a_cluster

  subroutine a_system_without_atoms_has_no_bonds()
    type(rgdesc_system) :: nothing
    type(rgdesc_common_neighbors) :: analysis
    type(rgdesc_template_matches) :: matches
    integer :: counts(3)
    integer, allocatable :: atoms(:, :)
    integer(c_int) :: status

    call nothing%init(reshape([real(c_double) ::], [3, 0]), status)
    call rgdesc_common_neighbor_analysis(nothing, 1.2_c_double, analysis, status)
    call check(status == RGDESC_OK, "bonds without atoms")
    call check(size(analysis%offsets) == 1 .and. all(analysis%offsets == 1), "one offset")
    call check(size(analysis%classes) == 0 .and. size(analysis%cutoffs) == 0, "no class")
    call rgdesc_polyhedral_template_matching(nothing, 0.1_c_double, matches, status)
    call check(status == RGDESC_OK .and. size(matches%quaternions) == 0, "no match")
    call rgdesc_ring_census(nothing, 1.2_c_double, counts, atoms, status)
    call check(status == RGDESC_OK .and. size(atoms) == 0 .and. all(counts == 0), "no ring")
  end subroutine a_system_without_atoms_has_no_bonds

  subroutine errors_leave_no_result()
    type(rgdesc_system) :: never_set
    type(rgdesc_common_neighbors) :: analysis
    type(rgdesc_template_matches) :: matches
    integer :: counts(3)
    integer, allocatable :: atoms(:, :)
    integer(c_int) :: status

    call rgdesc_common_neighbor_analysis(crystal, -1.0_c_double, analysis, status)
    call check(status == RGDESC_ERR_INVALID_CONFIG, "negative cutoff")
    call check(.not. allocated(analysis%classes), "bonds after an error")
    call rgdesc_polyhedral_template_matching(crystal, &
        ieee_value(1.0_c_double, ieee_quiet_nan), matches, status)
    call check(status == RGDESC_ERR_INVALID_CONFIG, "limit that is no number")
    counts = 7
    call rgdesc_ring_census(crystal, 1.2_c_double, counts, atoms, status)
    call check(status == RGDESC_ERR_INVALID_CONFIG, "rings of a crystal")
    call check(all(counts == 0) .and. .not. allocated(atoms), "rings after an error")

    call rgdesc_common_neighbor_analysis(never_set, 1.2_c_double, analysis, status)
    call check(status == RGDESC_ERR_NULL, "one cutoff without a system")
    call rgdesc_adaptive_common_neighbor_analysis(never_set, analysis, status)
    call check(status == RGDESC_ERR_NULL, "a cutoff for each atom without a system")
    call rgdesc_polyhedral_template_matching(never_set, 0.1_c_double, matches, status)
    call check(status == RGDESC_ERR_NULL, "templates without a system")
    call rgdesc_ring_census(never_set, 1.2_c_double, counts, atoms, status)
    call check(status == RGDESC_ERR_NULL, "rings without a system")
  end subroutine errors_leave_no_result
end program test_structure
