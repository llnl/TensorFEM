# Compiler
CXX = c++

ifndef TENSORFEM_TPLS_FARM
TENSORFEM_TPLS_FARM=.
endif

ifndef TENSORFEM_TPL_INSTALL_DIR
TENSORFEM_TPL_INSTALL_DIR=${TENSORFEM_TPLS_FARM}
endif

ifndef TENSORFEM_TOP_DIR
TENSORFEM_TOP_DIR=.
endif

MFEM_PATH=${TENSORFEM_TPL_INSTALL_DIR}/tpl/mfem
METIS_PATH=${TENSORFEM_TPL_INSTALL_DIR}/tpl/mfem_tpls/metis-5.1.0
BOBA_TOP_DIR=${TENSORFEM_TPL_INSTALL_DIR}/tpl/BoBa

TENSORFEM_SRC_DIR = ${TENSORFEM_TOP_DIR}/source
TENSORFEM_INC_DIR = ${TENSORFEM_TOP_DIR}/include/tensorfem

ifeq ($(TENSORFEM_CI),1)
override BOBA_CI := 1
endif

include ${BOBA_TOP_DIR}/Makefile_boba

ifeq ($(IS_MATRIX), matrix)
CXXFLAGS := ${CXXFLAGS} -Xcompiler "-Wno-sign-conversion"
else
CXXFLAGS := ${CXXFLAGS} -Wno-sign-conversion
endif

ifeq ($(TENSORFEM_CI),1)
CXX_DEFINES := ${CXX_DEFINES} -DTENSORFEM_CI
endif

# Compiler flags
INCLUDES := ${INCLUDES} -isystem ${TENSORFEM_INC_DIR} -isystem ${MFEM_PATH} -isystem ${BOBA_TOP_DIR}/include/BOBA

# Linker flags
LIBS := ${LIBS} -L${MFEM_PATH} -L${METIS_PATH}/lib -lmfem -lmetis

LINK = ${CXX} ${LINKFLAGS} ${CXX_DEFINES}
COMPILE=${CXX} ${CXXFLAGS} ${CXX_DEFINES} ${INCLUDES}
DEPFLAGS = -MD -MP -MF $(@:.o=.d) -MT $@

EXAMPLES_DIR=./examples

# Build rules
all: \
	tensor_fem${NAME_FLAG}.o \
	tutorial_basic \
	tutorial_qpt_extraction \
	integration \
	example_assembly \
	example_advection \
	example_advection_star \
	example_advection_circle_box \
	example_advection_empty_box \
	example_advection_block_cartesian \
	test_sparse_matrices \
	test_tensor_fes_map \
	test_fes_quadrature_map \
	test_advection_assembly \
	test_advection_boundary \
	test_explicit_integrators \
	test_implicit_integrators \

#
# TensorFEM
#
tensor_fem${NAME_FLAG}.o: ${TENSORFEM_SRC_DIR}/tensor_fem.cpp ${TENSORFEM_INC_DIR}/tensor_fem.hpp
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o tensor_fem${NAME_FLAG}.o

##
## tutorial_basic
##

tutorial_basic: tutorial_basic${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

tutorial_basic${NAME_FLAG}.out: tutorial_basic${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

tutorial_basic${NAME_FLAG}.o: ${EXAMPLES_DIR}/tutorial_basic/tutorial_basic.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
## integration
##
integration: integration${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"
integration${NAME_FLAG}.out: integration${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}
integration${NAME_FLAG}.o: ${EXAMPLES_DIR}/tutorial_integration/integration.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
## example_assembly
##

example_assembly: example_assembly${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

example_assembly${NAME_FLAG}.out: example_assembly${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

example_assembly${NAME_FLAG}.o: ${EXAMPLES_DIR}/example_assembly/example_assembly.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c ${EXAMPLES_DIR}/example_assembly/example_assembly.cpp -o example_assembly${NAME_FLAG}.o

##
## example_advection
##

example_advection: example_advection${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

example_advection${NAME_FLAG}.out: example_advection${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

example_advection${NAME_FLAG}.o: ${EXAMPLES_DIR}/example_advection/example_advection.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
## example_advection_star
##

example_advection_star: example_advection_star${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

example_advection_star${NAME_FLAG}.out: example_advection_star${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

example_advection_star${NAME_FLAG}.o: ${EXAMPLES_DIR}/example_advection_star/example_advection_star.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
## example_advection_circle_box
##

example_advection_circle_box: example_advection_circle_box${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

example_advection_circle_box${NAME_FLAG}.out: example_advection_circle_box${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

example_advection_circle_box${NAME_FLAG}.o: ${EXAMPLES_DIR}/example_advection_circle_box/example_advection_circle_box.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
## example_advection_empty_box
##

example_advection_empty_box: example_advection_empty_box${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

example_advection_empty_box${NAME_FLAG}.out: example_advection_empty_box${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

example_advection_empty_box${NAME_FLAG}.o: ${EXAMPLES_DIR}/example_advection_empty_box/example_advection_empty_box.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
## example_advection_block_cartesian
##

example_advection_block_cartesian: example_advection_block_cartesian${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"

example_advection_block_cartesian${NAME_FLAG}.out: example_advection_block_cartesian${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

example_advection_block_cartesian${NAME_FLAG}.o: ${EXAMPLES_DIR}/example_advection_block_cartesian/example_advection_block_cartesian.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## tutorial_qpt_extraction
##
tutorial_qpt_extraction: tutorial_qpt_extraction${NAME_FLAG}.out
	echo "Done making $@${NAME_FLAG}.out"
tutorial_qpt_extraction${NAME_FLAG}.out: tutorial_qpt_extraction${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}
tutorial_qpt_extraction${NAME_FLAG}.o: ${EXAMPLES_DIR}/tutorial_qpt_extraction/tutorial_qpt_extraction.cpp tensor_fem${NAME_FLAG}.o boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## MFEM-to-CSR conversion checks
test_sparse_matrices: test_sparse_matrices${NAME_FLAG}.out

test_sparse_matrices${NAME_FLAG}.out: test_sparse_matrices${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_sparse_matrices${NAME_FLAG}.o: tests/test_sparse_matrices.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## Owned tensor/FE mappings and nodal sampling checks
test_tensor_fes_map: test_tensor_fes_map${NAME_FLAG}.out

test_tensor_fes_map${NAME_FLAG}.out: test_tensor_fes_map${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_tensor_fes_map${NAME_FLAG}.o: tests/test_tensor_fes_map.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## Shared FE evaluation, load, and coefficient assembly checks
test_fes_quadrature_map: test_fes_quadrature_map${NAME_FLAG}.out

test_fes_quadrature_map${NAME_FLAG}.out: test_fes_quadrature_map${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_fes_quadrature_map${NAME_FLAG}.o: tests/test_fes_quadrature_map.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## Streaming assembly-level checks
test_advection_assembly: test_advection_assembly${NAME_FLAG}.out

test_advection_assembly${NAME_FLAG}.out: test_advection_assembly${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_advection_assembly${NAME_FLAG}.o: tests/test_advection_assembly.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## Boundary condition geometry and exact-solution checks
test_advection_boundary: test_advection_boundary${NAME_FLAG}.out

test_advection_boundary${NAME_FLAG}.out: test_advection_boundary${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_advection_boundary${NAME_FLAG}.o: ${TENSORFEM_TOP_DIR}/tests/test_advection_boundary.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## Callback-based explicit integration checks
test_explicit_integrators: test_explicit_integrators${NAME_FLAG}.out

test_explicit_integrators${NAME_FLAG}.out: test_explicit_integrators${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_explicit_integrators${NAME_FLAG}.o: tests/test_explicit_integrators.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

## Callback-based implicit integration checks
test_implicit_integrators: test_implicit_integrators${NAME_FLAG}.out

test_implicit_integrators${NAME_FLAG}.out: test_implicit_integrators${NAME_FLAG}.o boba${NAME_FLAG}.o
	${LINK} -o $@ $^ ${LIBS}

test_implicit_integrators${NAME_FLAG}.o: tests/test_implicit_integrators.cpp boba${NAME_FLAG}.o
	${COMPILE} ${OPTS} ${DEPFLAGS} -c $< -o $@

##
-include $(wildcard *.d)

# Clean rule
clean:
	rm -f *.out *.o *.d

cleanruns: clean
	rm -f *.mesh *.gf *.fes

# Phony targets
.PHONY: all clean
