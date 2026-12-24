project('rgdesc-fortran', 'fortran',
  version: '0.4.4',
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

tests = {
  'test_rgdesc': [],
  'test_structure': [],
  'test_systems': [],
}
# The layout test reads the C header with a C compiler.
if add_languages('c', native: false, required: false)
  tests += {'test_layout': ['test/layout.c']}
endif
foreach name, sources : tests
  test(name, executable(name,
    ['test' / name + '.f90'] + sources,
    dependencies: [rgdesc_fortran_dep],
  ))
endforeach
