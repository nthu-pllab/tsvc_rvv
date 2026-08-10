
include ../makefiles/Makefile.defs

COMMON_FILES=dummy.o common.o

ref_src = tsvc_ref.c # wcwang: If not added, for GNU build, error "undefined reference to sxxx_ref"
REF_OBJS = $(ref_src:.c=.o)

BIN_DIR=../bin/$(COMPILER)

libs=-lm

all : $(BIN_DIR)/tsvc_vec $(BIN_DIR)/tsvc_novec

$(BIN_DIR)/tsvc_% : tsvc_%.o $(COMMON_FILES) $(REF_OBJS)
	@mkdir -p $(BIN_DIR)
	$(CC) $(ldflags) $^ $(libs) -o $@$(SUFFIX)

%_novec.o:%.c .FORCE
	$(CC) $(flags) $(novecflags) -c -o $@ $<

%_vec.o:%.c .FORCE
	$(CC) $(flags) $(vecflags) -c -o $@ $<

# Compiled with IEEE math flags to make initialisation/checksum calculations more reproducable
# Be wary that PGI doesn't respect IEEE properly with vectorisation
%.o:%.c .FORCE
	$(CC) $(flags) $(vecflags) $(ieee_math_flags) -c -o $@ $<

.PHONY: .FORCE clean
.FORCE:
	@true

clean :
	rm -f *.o *.s

