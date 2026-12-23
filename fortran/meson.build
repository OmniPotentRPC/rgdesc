project('rgdesc-fortran', 'fortran',
  version: '0.4.0',
  license: 'MIT',
  default_options: ['warning_level=2', 'buildtype=release']
)

rgdesc_c_dep = dependency('rgdesc', required: true)

rgdesc_fortran_lib = library('rgdesc_fortran',
  ['src/rgdesc_ffi.f90', 'src/rgdesc.f90'],
  dependencies: [rgdesc_c_dep],
  install: true,
)

rgdesc_fortran_dep = declare_dependency(
  link_with: rgdesc_fortran_lib,
  dependencies: [rgdesc_c_dep],
)

foreach name : ['test_rgdesc', 'test_systems']
  test(name, executable(name,
    'test' / name + '.f90',
    dependencies: [rgdesc_fortran_dep],
  ))
endforeach
