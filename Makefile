#
# stag4dns Makefile
#
#   make                              CPU build: GNU (or any MPI wrapper) + FFTW3
#   make ACC=1                        CPU build with the OpenACC directives (gfortran -fopenacc, host
#                                     fallback; checks the directives)
#   make GPU=1                        GPU build with nvfortran: OpenACC + cuFFT, GPU-aware MPI
#   make CONFIG=configs/arrhenius.mk  NSC Arrhenius (GH200), see that file for the module to load
#   make tests                        verification programs (tests/run_tests.sh runs them)
#   make DEBUG=1                      CPU debug build (bounds checks, FPE traps)
#
# Machine settings can be put in a file and passed with CONFIG=... (as in HiCHAN).
#
CONFIG ?=
ifneq ($(strip $(CONFIG)),)
include $(CONFIG)
endif

ifeq ($(origin FC),default)
FC := mpif90
endif
GPU      ?= 0
ACC      ?= 0
DEBUG    ?= 0
GPU_CC   ?= cc90
FFTW_INC ?= /usr/include
FFTW_LIB ?= -lfftw3

BUILDDIR := build
DEFINES  :=
INCS     :=
LIBS     :=

ifeq ($(strip $(GPU)),1)
  # NVIDIA HPC SDK (nvfortran): OpenACC on the GPU, cuFFT
  FFLAGS  ?= -O3 -fast
  FFLAGS  += -cpp -acc -cuda -gpu=$(GPU_CC) -Minfo=accel
  MODFLAG := -module $(BUILDDIR)
  DEFINES += -D_GPU
  LIBS    += -cudalib=cufft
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
  MODFLAG := -J$(BUILDDIR)
  INCS    += -I$(FFTW_INC)
  LIBS    += $(FFTW_LIB)
endif

SRC = src/mod_types.f90 src/mod_timer.f90 src/mod_param.f90 src/mod_decomp.F90 src/mod_grid.f90 \
      src/mod_fft.F90 src/mod_poisson.f90 src/mod_rhs.f90 src/mod_implicit.f90 src/mod_scalar.f90 \
      src/mod_diag.f90 src/mod_stats.f90 src/mod_io.f90
OBJ := $(patsubst src/%,$(BUILDDIR)/%,$(SRC:.f90=.o))
OBJ := $(OBJ:.F90=.o)
TESTS := test_ops test_poisson test_energy test_conv

.PHONY: all clean tests
all: stag4dns

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# sources are compiled in the order of SRC (module dependencies)
$(BUILDDIR)/%.o: src/%.f90 | $(BUILDDIR)
	$(FC) $(FFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@
$(BUILDDIR)/%.o: src/%.F90 | $(BUILDDIR)
	$(FC) $(FFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@
$(BUILDDIR)/%.o: tests/%.f90 $(OBJ) | $(BUILDDIR)
	$(FC) $(FFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@

# module dependencies
$(BUILDDIR)/mod_param.o:    $(BUILDDIR)/mod_types.o
$(BUILDDIR)/mod_timer.o:    $(BUILDDIR)/mod_types.o
$(BUILDDIR)/mod_decomp.o:   $(BUILDDIR)/mod_types.o
$(BUILDDIR)/mod_grid.o:     $(BUILDDIR)/mod_param.o $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_fft.o:      $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_poisson.o:  $(BUILDDIR)/mod_fft.o $(BUILDDIR)/mod_grid.o $(BUILDDIR)/mod_timer.o
$(BUILDDIR)/mod_rhs.o:      $(BUILDDIR)/mod_decomp.o $(BUILDDIR)/mod_timer.o
$(BUILDDIR)/mod_implicit.o: $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_scalar.o:   $(BUILDDIR)/mod_decomp.o $(BUILDDIR)/mod_timer.o
$(BUILDDIR)/mod_diag.o:     $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/mod_stats.o:    $(BUILDDIR)/mod_grid.o
$(BUILDDIR)/mod_io.o:       $(BUILDDIR)/mod_decomp.o
$(BUILDDIR)/stag4dns.o:     $(OBJ)

stag4dns: $(OBJ) $(BUILDDIR)/stag4dns.o
	$(FC) $(FFLAGS) -o $@ $^ $(LIBS)

$(BUILDDIR)/stag4dns.o: src/stag4dns.f90 $(OBJ) | $(BUILDDIR)
	$(FC) $(FFLAGS) $(DEFINES) $(INCS) $(MODFLAG) -c $< -o $@

tests: $(TESTS)
$(TESTS): %: $(OBJ) $(BUILDDIR)/%.o
	$(FC) $(FFLAGS) -o $@ $^ $(LIBS)

clean:
	rm -rf $(BUILDDIR) stag4dns $(TESTS)
