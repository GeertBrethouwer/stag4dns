#
# stag4dns Makefile
#
#   make                              CPU build: GNU (or any MPI wrapper) + FFTW3
#   make ACC=1                        CPU build with the OpenACC directives (gfortran -fopenacc, host
#                                     fallback; checks the directives)
#   make GPU=1                        GPU build with nvfortran: OpenACC + cuFFT, NCCL transposes and halo
#                                     exchanges (NCCL=0: without NCCL, GPU-aware MPI only)
#   make CONFIG=configs/arrhenius.mk  NSC Arrhenius (GH200), see that file for the module to load
#   make tests                        verification programs (tests/run_tests.sh runs them)
#   make DEBUG=1                      CPU debug build (bounds checks, FPE traps)
#   make ACC=1 NCCL_MOCK=1            test of the NCCL code path on the CPU with an MPI mock of NCCL
#
# Machine settings can be put in a file and passed with CONFIG=... (as in HiCHAN).
#
# The executable runs only on the processor type it was built for (NSC Arrhenius: x86_64 login nodes,
# aarch64 GH200 nodes). The processor type and the compiler settings are recorded in build/.arch; when
# they change (e.g. make run on a GPU node after a build on the login node) everything is rebuilt.
#
CONFIG ?=
ifneq ($(strip $(CONFIG)),)
include $(CONFIG)
endif

ifeq ($(origin FC),default)
FC := mpif90
endif
ifeq ($(origin CC),default)
CC := mpicc
endif
GPU      ?= 0
ACC      ?= 0
DEBUG    ?= 0
GPU_CC   ?= cc90
NCCL     ?= 1
NCCL_MOCK ?= 0
FFTW_INC ?= /usr/include
FFTW_LIB ?= -lfftw3

BUILDDIR := build
DEFINES  :=
INCS     :=
LIBS     :=
COBJ     :=
RHS_MAXREG ?= 0
IMPL_MAXREG ?= 0
# U2MINB=n (CUF=1): minimum blocks per SM in the launch bound of mom_u2_kernel (mod_cuf.F90; default 2,
#   at most 128 registers; 1: up to 255)
U2MINB ?=

ifeq ($(strip $(GPU)),1)
  # NVIDIA HPC SDK (nvfortran): OpenACC on the GPU, cuFFT
  FFLAGS  ?= -O3 -fast
  FFLAGS  += -cpp -acc -cuda -gpu=$(GPU_CC) -Minfo=accel
  # RHS_MAXREG=n: register limit of the GPU kernels of mod_rhs (momentum right-hand side) only, e.g.
  #   make CONFIG=configs/arrhenius.mk RHS_MAXREG=128      (0: no limit)
  # (a separate variable XFLAGS in the compile rules: a CONFIG file may define FFLAGS with :=)
  ifneq ($(filter-out 0,$(strip $(RHS_MAXREG))),)
    $(BUILDDIR)/mod_rhs.o: private XFLAGS = -gpu=$(GPU_CC),maxregcount:$(strip $(RHS_MAXREG))
  endif
  # IMPL_MAXREG=n: the same for the column solvers of mod_implicit (helmholtz_oop, helmholtz_oop2), e.g.
  #   make CONFIG=configs/arrhenius.mk IMPL_MAXREG=64      (0: no limit)
  ifneq ($(filter-out 0,$(strip $(IMPL_MAXREG))),)
    $(BUILDDIR)/mod_implicit.o: private XFLAGS = -gpu=$(GPU_CC),maxregcount:$(strip $(IMPL_MAXREG))
  endif
  MODFLAG := -module $(BUILDDIR)
  DEFINES += -D_GPU
  # CUF=1: CUDA Fortran test kernels of mod_cuf.F90 (switches mom_cuf, scal_cuf in &parallel)
  ifeq ($(strip $(CUF)),1)
    DEFINES += -D_CUF
    ifneq ($(strip $(U2MINB)),)
      DEFINES += -DU2MINB=$(strip $(U2MINB))
    endif
    CUFSRC  := src/mod_cuf.F90
  endif
  ifeq ($(strip $(NCCL)),1)
    DEFINES += -D_NCCL
    COBJ    += $(BUILDDIR)/s4_nccl.o
    LIBS    += -cudalib=cufft,nccl
  else
    LIBS    += -cudalib=cufft
  endif
else ifneq ($(findstring nvfortran,$(shell $(FC) --version 2>/dev/null | head -2)),)
  # nvfortran on the CPU (FFTW)
  FFLAGS  ?= -O3 -fast
  FFLAGS  += -cpp
  MODFLAG := -module $(BUILDDIR)
  INCS    += -I$(FFTW_INC)
  LIBS    += $(FFTW_LIB)
else
  # GNU
  ifeq ($(strip $(DEBUG)),1)
    FFLAGS ?= -O0 -g -fbacktrace -fcheck=all -ffpe-trap=invalid,zero,overflow -Wall -Wno-unused-dummy-argument
  else
    FFLAGS ?= -O3 -march=native
  endif
  FFLAGS  += -cpp -ffree-line-length-none -fno-range-check
  ifeq ($(strip $(ACC)),1)
    FFLAGS += -fopenacc
  endif
  ifeq ($(strip $(NCCL_MOCK)),1)
    DEFINES += -D_NCCL
    COBJ    += $(BUILDDIR)/s4_nccl.o $(BUILDDIR)/mock_nccl.o
  endif
  MODFLAG := -J$(BUILDDIR)
  INCS    += -I$(FFTW_INC)
  LIBS    += $(FFTW_LIB)
endif

SRC = src/mod_types.f90 src/mod_timer.f90 src/mod_param.f90 src/mod_decomp.F90 src/mod_grid.f90 \
      src/mod_fft.F90 src/mod_poisson.f90 $(CUFSRC) src/mod_rhs.f90 src/mod_implicit.f90 src/mod_scalar.f90 \
      src/mod_diag.f90 src/mod_stats.f90 src/mod_io.f90
OBJ := $(patsubst src/%,$(BUILDDIR)/%,$(SRC:.f90=.o))
OBJ := $(OBJ:.F90=.o)
TESTS := test_ops test_poisson test_energy test_conv

.PHONY: all clean tests FORCE
all: stag4dns

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# processor type + compiler settings of the build (rebuild everything when they change)
STAMP := $(BUILDDIR)/.arch
STAMPTXT := $(shell uname -m) $(FC) $(CC) $(FFLAGS) $(DEFINES) $(LIBS) rhs_maxreg=$(strip $(RHS_MAXREG)) impl_maxreg=$(strip $(IMPL_MAXREG))
$(STAMP): FORCE | $(BUILDDIR)
	@echo '$(STAMPTXT)' | cmp -s - $@ || echo '$(STAMPTXT)' > $@
FORCE:

# sources are compiled in the order of SRC (module dependencies)
$(BUILDDIR)/%.o: src/%.f90 $(STAMP) | $(BUILDDIR)
	$(FC) $(FFLAGS) $(XFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@
$(BUILDDIR)/%.o: src/%.F90 $(STAMP) | $(BUILDDIR)
	$(FC) $(FFLAGS) $(XFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@
$(BUILDDIR)/s4_nccl.o: src/s4_nccl.c $(STAMP) | $(BUILDDIR)
	$(CC) -O2 -c $< -o $@
$(BUILDDIR)/mock_nccl.o: tests/mock_nccl.c $(STAMP) | $(BUILDDIR)
	$(CC) -O2 -c $< -o $@
$(BUILDDIR)/%.o: tests/%.f90 $(OBJ) $(STAMP) | $(BUILDDIR)
	$(FC) $(FFLAGS) $(XFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@

# module dependencies
$(BUILDDIR)/mod_param.o:    $(BUILDDIR)/mod_types.o
$(BUILDDIR)/mod_timer.o:    $(BUILDDIR)/mod_types.o
$(BUILDDIR)/mod_decomp.o:   $(BUILDDIR)/mod_types.o $(BUILDDIR)/mod_param.o $(BUILDDIR)/mod_timer.o
$(BUILDDIR)/mod_grid.o:     $(BUILDDIR)/mod_param.o $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_fft.o:      $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_poisson.o:  $(BUILDDIR)/mod_fft.o $(BUILDDIR)/mod_grid.o $(BUILDDIR)/mod_timer.o
$(BUILDDIR)/mod_cuf.o:      $(BUILDDIR)/mod_types.o src/proj_kernels.inc
$(BUILDDIR)/mod_rhs.o:      $(patsubst src/%.F90,$(BUILDDIR)/%.o,$(CUFSRC)) $(BUILDDIR)/mod_decomp.o $(BUILDDIR)/mod_timer.o src/mom_u.inc src/mom_v.inc src/mom_w.inc \
                             src/mom_u_c.inc src/mom_v_c.inc src/mom_w_c.inc src/mom_u_v.inc src/mom_v_v.inc src/mom_w_v.inc
$(BUILDDIR)/mod_implicit.o: $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_scalar.o:   $(BUILDDIR)/mod_rhs.o $(BUILDDIR)/mod_decomp.o $(BUILDDIR)/mod_timer.o src/scal_rhs.inc
$(BUILDDIR)/mod_diag.o:     $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_stats.o:    $(BUILDDIR)/mod_grid.o
$(BUILDDIR)/mod_io.o:       $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/stag4dns.o:     $(OBJ)

stag4dns: $(OBJ) $(COBJ) $(BUILDDIR)/stag4dns.o
	$(FC) $(FFLAGS) -o $@ $^ $(LIBS)

$(BUILDDIR)/stag4dns.o: src/stag4dns.f90 $(OBJ) $(STAMP) | $(BUILDDIR)
	$(FC) $(FFLAGS) $(XFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@

tests: $(TESTS)
$(TESTS): %: $(OBJ) $(COBJ) $(BUILDDIR)/%.o
	$(FC) $(FFLAGS) -o $@ $^ $(LIBS)

clean:
	rm -rf $(BUILDDIR) stag4dns $(TESTS)
