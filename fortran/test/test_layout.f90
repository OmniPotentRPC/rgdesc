!> The types of `rgdesc_ffi` against the structs of `rgdesc.h`. `layout.c` writes a struct through
!> its C declaration, and this program reads it through the Fortran type: a component with another
!> place or another kind does not read its number, and a default value has to be the one of C.
program test_layout
  use, intrinsic :: iso_c_binding
  use rgdesc_ffi
  implicit none

  interface numbered
    subroutine numbered_version(x, extent) bind(c, name="numbered_rgdesc_version_t")
      import :: c_size_t, rgdesc_version_t
      type(rgdesc_version_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_version

    subroutine numbered_system(x, extent) bind(c, name="numbered_rgdesc_system_t")
      import :: c_size_t, rgdesc_system_t
      type(rgdesc_system_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_system

    subroutine numbered_soap(x, extent) bind(c, name="numbered_rgdesc_soap_config_t")
      import :: c_size_t, rgdesc_soap_config_t
      type(rgdesc_soap_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_soap

    subroutine numbered_ace(x, extent) bind(c, name="numbered_rgdesc_ace_config_t")
      import :: c_size_t, rgdesc_ace_config_t
      type(rgdesc_ace_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_ace

    subroutine numbered_pair(x, extent) bind(c, name="numbered_rgdesc_pair_config_t")
      import :: c_size_t, rgdesc_pair_config_t
      type(rgdesc_pair_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_pair

    subroutine numbered_pair_angular_chiral(x, extent) &
        bind(c, name="numbered_rgdesc_pair_angular_chiral_config_t")
      import :: c_size_t, rgdesc_pair_angular_chiral_config_t
      type(rgdesc_pair_angular_chiral_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_pair_angular_chiral

    subroutine numbered_steinhardt(x, extent) bind(c, name="numbered_rgdesc_steinhardt_config_t")
      import :: c_size_t, rgdesc_steinhardt_config_t
      type(rgdesc_steinhardt_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_steinhardt

    subroutine numbered_pullback(x, extent) bind(c, name="numbered_rgdesc_pullback_config_t")
      import :: c_size_t, rgdesc_pullback_config_t
      type(rgdesc_pullback_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_pullback

    subroutine numbered_sparse(x, extent) bind(c, name="numbered_rgdesc_sparse_t")
      import :: c_size_t, rgdesc_sparse_t
      type(rgdesc_sparse_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_sparse

    subroutine numbered_cna(x, extent) bind(c, name="numbered_rgdesc_cna_t")
      import :: c_size_t, rgdesc_cna_t
      type(rgdesc_cna_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_cna

    subroutine numbered_align_cloud(x, extent) bind(c, name="numbered_rgdesc_align_cloud_t")
      import :: c_size_t, rgdesc_align_cloud_t
      type(rgdesc_align_cloud_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_cloud

    subroutine numbered_align_fit_config(x, extent) &
        bind(c, name="numbered_rgdesc_align_fit_config_t")
      import :: c_size_t, rgdesc_align_fit_config_t
      type(rgdesc_align_fit_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_fit_config

    subroutine numbered_align_fit(x, extent) bind(c, name="numbered_rgdesc_align_fit_t")
      import :: c_size_t, rgdesc_align_fit_t
      type(rgdesc_align_fit_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_fit

    subroutine numbered_align_assign_config(x, extent) &
        bind(c, name="numbered_rgdesc_align_assign_config_t")
      import :: c_size_t, rgdesc_align_assign_config_t
      type(rgdesc_align_assign_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_assign_config

    subroutine numbered_align_assign_out(x, extent) &
        bind(c, name="numbered_rgdesc_align_assign_out_t")
      import :: c_size_t, rgdesc_align_assign_out_t
      type(rgdesc_align_assign_out_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_assign_out

    subroutine numbered_align_match_config(x, extent) &
        bind(c, name="numbered_rgdesc_align_match_config_t")
      import :: c_size_t, rgdesc_align_match_config_t
      type(rgdesc_align_match_config_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_match_config

    subroutine numbered_align_match_out(x, extent) &
        bind(c, name="numbered_rgdesc_align_match_out_t")
      import :: c_size_t, rgdesc_align_match_out_t
      type(rgdesc_align_match_out_t), intent(out) :: x
      integer(c_size_t), intent(out) :: extent(2)
    end subroutine numbered_align_match_out
  end interface numbered

  interface defaults
    subroutine default_version(x) bind(c, name="default_rgdesc_version_t")
      import :: rgdesc_version_t
      type(rgdesc_version_t), intent(out) :: x
    end subroutine default_version

    subroutine default_system(x) bind(c, name="default_rgdesc_system_t")
      import :: rgdesc_system_t
      type(rgdesc_system_t), intent(out) :: x
    end subroutine default_system

    subroutine default_soap(x) bind(c, name="default_rgdesc_soap_config_t")
      import :: rgdesc_soap_config_t
      type(rgdesc_soap_config_t), intent(out) :: x
    end subroutine default_soap

    subroutine default_ace(x) bind(c, name="default_rgdesc_ace_config_t")
      import :: rgdesc_ace_config_t
      type(rgdesc_ace_config_t), intent(out) :: x
    end subroutine default_ace

    subroutine default_pair(x) bind(c, name="default_rgdesc_pair_config_t")
      import :: rgdesc_pair_config_t
      type(rgdesc_pair_config_t), intent(out) :: x
    end subroutine default_pair

    subroutine default_pair_angular_chiral(x) &
        bind(c, name="default_rgdesc_pair_angular_chiral_config_t")
      import :: rgdesc_pair_angular_chiral_config_t
      type(rgdesc_pair_angular_chiral_config_t), intent(out) :: x
    end subroutine default_pair_angular_chiral

    subroutine default_steinhardt(x) bind(c, name="default_rgdesc_steinhardt_config_t")
      import :: rgdesc_steinhardt_config_t
      type(rgdesc_steinhardt_config_t), intent(out) :: x
    end subroutine default_steinhardt

    subroutine default_pullback(x) bind(c, name="default_rgdesc_pullback_config_t")
      import :: rgdesc_pullback_config_t
      type(rgdesc_pullback_config_t), intent(out) :: x
    end subroutine default_pullback

    subroutine default_align_fit_config(x) bind(c, name="default_rgdesc_align_fit_config_t")
      import :: rgdesc_align_fit_config_t
      type(rgdesc_align_fit_config_t), intent(out) :: x
    end subroutine default_align_fit_config

    subroutine default_align_match_config(x) bind(c, name="default_rgdesc_align_match_config_t")
      import :: rgdesc_align_match_config_t
      type(rgdesc_align_match_config_t), intent(out) :: x
    end subroutine default_align_match_config
  end interface defaults

  !> All numbers of a struct in the order of the header, a pointer as its address.
  interface values
    procedure :: version_values, system_values, soap_values, ace_values, pair_values
    procedure :: pair_angular_chiral_values, steinhardt_values, pullback_values, sparse_values
    procedure :: cna_values, align_cloud_values, align_fit_config_values, align_fit_values
    procedure :: align_assign_config_values, align_assign_out_values
    procedure :: align_match_config_values, align_match_out_values
  end interface values

  integer(c_size_t) :: extent(2)
  type(rgdesc_version_t) :: version, initial_version
  type(rgdesc_system_t) :: system, initial_system
  type(rgdesc_soap_config_t) :: soap, initial_soap
  type(rgdesc_ace_config_t) :: ace, initial_ace
  type(rgdesc_pair_config_t) :: pair, initial_pair
  type(rgdesc_pair_angular_chiral_config_t) :: chiral, initial_chiral
  type(rgdesc_steinhardt_config_t) :: steinhardt, initial_steinhardt
  type(rgdesc_pullback_config_t) :: pullback, initial_pullback
  type(rgdesc_sparse_t) :: sparse
  type(rgdesc_cna_t) :: cna
  type(rgdesc_align_cloud_t) :: align_cloud
  type(rgdesc_align_fit_config_t) :: align_fit_config, initial_align_fit_config
  type(rgdesc_align_fit_t) :: align_fit
  type(rgdesc_align_assign_config_t) :: align_assign_config
  type(rgdesc_align_assign_out_t) :: align_assign_out
  type(rgdesc_align_match_config_t) :: align_match_config, initial_align_match_config
  type(rgdesc_align_match_out_t) :: align_match_out

  call numbered(version, extent)
  call check_numbers("rgdesc_version_t", extent, c_sizeof(version), values(version))
  call defaults(version)
  call check_defaults("rgdesc_version_t", values(initial_version), values(version))

  call numbered(system, extent)
  call check_numbers("rgdesc_system_t", extent, c_sizeof(system), values(system))
  call defaults(system)
  call check_defaults("rgdesc_system_t", values(initial_system), values(system))

  call numbered(soap, extent)
  call check_numbers("rgdesc_soap_config_t", extent, c_sizeof(soap), values(soap))
  call defaults(soap)
  call check_defaults("rgdesc_soap_config_t", values(initial_soap), values(soap))

  call numbered(ace, extent)
  call check_numbers("rgdesc_ace_config_t", extent, c_sizeof(ace), values(ace))
  call defaults(ace)
  call check_defaults("rgdesc_ace_config_t", values(initial_ace), values(ace))

  call numbered(pair, extent)
  call check_numbers("rgdesc_pair_config_t", extent, c_sizeof(pair), values(pair))
  call defaults(pair)
  call check_defaults("rgdesc_pair_config_t", values(initial_pair), values(pair))

  call numbered(chiral, extent)
  call check_numbers("rgdesc_pair_angular_chiral_config_t", extent, c_sizeof(chiral), &
      values(chiral))
  call defaults(chiral)
  call check_defaults("rgdesc_pair_angular_chiral_config_t", values(initial_chiral), &
      values(chiral))

  call numbered(steinhardt, extent)
  call check_numbers("rgdesc_steinhardt_config_t", extent, c_sizeof(steinhardt), &
      values(steinhardt))
  call defaults(steinhardt)
  call check_defaults("rgdesc_steinhardt_config_t", values(initial_steinhardt), &
      values(steinhardt))

  call numbered(pullback, extent)
  call check_numbers("rgdesc_pullback_config_t", extent, c_sizeof(pullback), values(pullback))
  call defaults(pullback)
  call check_defaults("rgdesc_pullback_config_t", values(initial_pullback), values(pullback))

  ! The library fills these two, so the header has no default values for them.
  call numbered(sparse, extent)
  call check_numbers("rgdesc_sparse_t", extent, c_sizeof(sparse), values(sparse))
  call numbered(cna, extent)
  call check_numbers("rgdesc_cna_t", extent, c_sizeof(cna), values(cna))

  call numbered(align_cloud, extent)
  call check_numbers("rgdesc_align_cloud_t", extent, c_sizeof(align_cloud), values(align_cloud))
  call numbered(align_fit_config, extent)
  call check_numbers("rgdesc_align_fit_config_t", extent, c_sizeof(align_fit_config), &
      values(align_fit_config))
  call defaults(align_fit_config)
  call check_defaults("rgdesc_align_fit_config_t", values(initial_align_fit_config), &
      values(align_fit_config))
  call numbered(align_fit, extent)
  call check_numbers("rgdesc_align_fit_t", extent, c_sizeof(align_fit), values(align_fit))
  call numbered(align_assign_config, extent)
  call check_numbers("rgdesc_align_assign_config_t", extent, c_sizeof(align_assign_config), &
      values(align_assign_config))
  call numbered(align_assign_out, extent)
  call check_numbers("rgdesc_align_assign_out_t", extent, c_sizeof(align_assign_out), &
      values(align_assign_out))
  call numbered(align_match_config, extent)
  call check_numbers("rgdesc_align_match_config_t", extent, c_sizeof(align_match_config), &
      values(align_match_config))
  call defaults(align_match_config)
  call check_defaults("rgdesc_align_match_config_t", values(initial_align_match_config), &
      values(align_match_config))
  call numbered(align_match_out, extent)
  call check_numbers("rgdesc_align_match_out_t", extent, c_sizeof(align_match_out), &
      values(align_match_out))

  print *, "rgdesc Fortran layout PASSED"

contains

  !> `extent` holds the bytes and the number of values of the C struct.
  subroutine check_numbers(name, extent, bytes, found)
    character(*), intent(in) :: name
    integer(c_size_t), intent(in) :: extent(2)
    integer(c_size_t), intent(in) :: bytes
    real(c_double), intent(in) :: found(:)
    integer :: i

    if (bytes /= extent(1)) then
      print *, name, ": ", bytes, " bytes in Fortran, ", extent(1), " in C"
      error stop 1
    end if
    if (size(found, kind=c_size_t) /= extent(2)) then
      print *, name, ": ", size(found), " values in Fortran, ", extent(2), " in C"
      error stop 1
    end if
    do i = 1, size(found)
      ! `<=` is false for a NaN, too.
      if (.not. abs(found(i) - i) <= 0.0_c_double) then
        print *, name, ": value ", i, " of the header reads ", found(i)
        error stop 1
      end if
    end do
  end subroutine check_numbers

  subroutine check_defaults(name, fortran, c)
    character(*), intent(in) :: name
    real(c_double), intent(in) :: fortran(:)
    real(c_double), intent(in) :: c(:)
    integer :: i

    do i = 1, size(c)
      if (.not. abs(fortran(i) - c(i)) <= 0.0_c_double) then
        print *, name, ": default of value ", i, " is ", fortran(i), " in Fortran, ", c(i), " in C"
        error stop 1
      end if
    end do
  end subroutine check_defaults

  pure function address(pointer) result(number)
    type(c_ptr), intent(in) :: pointer
    integer(c_intptr_t) :: number

    number = transfer(pointer, number)
  end function address

  pure function version_values(x) result(v)
    type(rgdesc_version_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%major, x%minor]
  end function version_values

  pure function system_values(x) result(v)
    type(rgdesc_system_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%n_atoms, &
        address(x%positions), address(x%atomic_numbers), address(x%moving_mask), x%cell_kind, &
        x%cell, x%periodic]
  end function system_values

  pure function soap_values(x) result(v)
    type(rgdesc_soap_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%cutoff, &
        x%smoothing_kind, x%radial_basis, x%smoothing_width, x%gaussian_width, x%max_radial, &
        x%max_angular, x%include_l0, x%off_diagonal_sqrt2, x%auto_scale_enabled, x%pad0, &
        x%center_atom_weight, x%auto_cutoff_factor, x%auto_gaussian_factor, &
        x%auto_smoothing_factor, x%aggregation, x%normalization, address(x%species_vocab), &
        x%n_species]
  end function soap_values

  pure function ace_values(x) result(v)
    type(rgdesc_ace_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%cutoff, &
        x%smoothing_kind, x%radial_basis, x%smoothing_width, x%gaussian_width, x%max_radial, &
        x%max_angular, x%aggregation, x%normalization, address(x%species_vocab), x%n_species]
  end function ace_values

  pure function pair_values(x) result(v)
    type(rgdesc_pair_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%eps, x%alpha, x%beta, &
        x%r_eq, x%include_moving_frozen, x%pad0]
  end function pair_values

  pure function pair_angular_chiral_values(x) result(v)
    type(rgdesc_pair_angular_chiral_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%cutoff, &
        x%smoothing_kind, x%n_radial_bins, x%smoothing_width, x%n_angular_bins, &
        x%include_chiral, x%pad0]
  end function pair_angular_chiral_values

  pure function steinhardt_values(x) result(v)
    type(rgdesc_steinhardt_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%cutoff, &
        x%smoothing_kind, x%aggregation, x%smoothing_width, x%norm_eps, x%normalization, &
        x%averaged_qbar, x%pad0, address(x%l_values), x%n_l_values]
  end function steinhardt_values

  pure function pullback_values(x) result(v)
    type(rgdesc_pullback_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%damping, &
        x%trust_radius, x%length_scale]
  end function pullback_values

  pure function sparse_values(x) result(v)
    type(rgdesc_sparse_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%n_centers, x%d_atom, &
        x%n_blocks, address(x%features), address(x%center_indices), address(x%center_species), &
        address(x%support_offsets), address(x%support), address(x%blocks)]
  end function sparse_values

  pure function cna_values(x) result(v)
    type(rgdesc_cna_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%n_atoms, x%n_bonds, &
        address(x%classes), address(x%cutoffs), address(x%offsets), address(x%neighbors), &
        address(x%shifts), address(x%signatures)]
  end function cna_values

  pure function align_cloud_values(x) result(v)
    type(rgdesc_align_cloud_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%n_atoms, &
        address(x%positions), address(x%species), address(x%masses), address(x%cell), &
        x%periodic, x%pad]
  end function align_cloud_values

  pure function align_fit_config_values(x) result(v)
    type(rgdesc_align_fit_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%center, x%motion, &
        x%tie, x%parity, x%scale, x%periodic, x%summation, x%residual, x%solver, &
        x%degenerate, x%tie_tolerance, x%rank_point, x%rank_axis, x%fixed_reference, &
        x%fixed_mobile]
  end function align_fit_config_values

  pure function align_fit_values(x) result(v)
    type(rgdesc_align_fit_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%rotation, x%quaternion, &
        x%scale, x%reference_center, x%mobile_center, x%translation, x%rmsd, x%axis, &
        x%reflected, x%orientation, x%pad]
  end function align_fit_values

  pure function align_assign_config_values(x) result(v)
    type(rgdesc_align_assign_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%method, x%cost, &
        x%solver, x%has_limit, x%limit]
  end function align_assign_config_values

  pure function align_assign_out_values(x) result(v)
    type(rgdesc_align_assign_out_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, address(x%reference_index), &
        address(x%mobile_index), address(x%distances), x%capacity, x%count, x%total]
  end function align_assign_out_values

  pure function align_match_config_values(x) result(v)
    type(rgdesc_align_match_config_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, x%kmax, x%accept, &
        x%budget, x%search, x%anchors, x%assignment, x%score, x%refine, x%rounds, x%guard, &
        x%has_accept, x%has_budget, x%extra_frames, address(x%anchor_reference), &
        x%n_anchor_reference, address(x%anchor_mobile), x%n_anchor_mobile, &
        align_fit_config_values(x%fit)]
  end function align_match_config_values

  pure function align_match_out_values(x) result(v)
    type(rgdesc_align_match_out_t), intent(in) :: x
    real(c_double), allocatable :: v(:)

    v = [real(c_double) :: x%version%major, x%version%minor, x%flags, align_fit_values(x%fit), &
        address(x%reference_index), address(x%mobile_index), address(x%distances), x%capacity, &
        x%count, x%hausdorff, x%evaluated, x%source, x%pad]
  end function align_match_out_values
end program test_layout
