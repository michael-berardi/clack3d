# Clack3D Build & Release Makefile
# Pure-Clack 3D physics engine (zero unsafe, zero external crates).

NAME      := clack3d
BIN       := $(NAME)
CLACK     ?= clack
VERSION   ?= $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' clack.toml | head -n 1)
BUILD_DIR ?= build
DIST_DIR  ?= dist
WASM_DIR  := $(BUILD_DIR)/wasm
WASM_TARGET ?= wasm32-wasi
PREFIX    ?= $(HOME)/.local

BENCH     ?= all
WORKERS   ?= 6
REPEATS   ?= 2

OS_RAW    := $(shell uname -s)
ARCH_RAW  := $(shell uname -m)

ifeq ($(OS_RAW),Linux)
	PLATFORM_OS := linux
	SHLIB_EXT   := so
else ifneq ($(wildcard /System/Library/CoreServices/SystemVersion.plist),)
	PLATFORM_OS := macos
	SHLIB_EXT   := dylib
else
	PLATFORM_OS := $(shell printf '%s' "$(OS_RAW)" | tr '[:upper:]' '[:lower:]')
	SHLIB_EXT   := so
endif

ifeq ($(ARCH_RAW),aarch64)
	PLATFORM_ARCH := arm64
else ifeq ($(ARCH_RAW),arm64)
	PLATFORM_ARCH := arm64
else ifeq ($(ARCH_RAW),x86_64)
	PLATFORM_ARCH := x86_64
else
	PLATFORM_ARCH := $(ARCH_RAW)
endif

PLATFORM  := $(PLATFORM_OS)-$(PLATFORM_ARCH)

BIN_OUT    := $(BUILD_DIR)/$(BIN)
CDYLIB_OUT := $(BUILD_DIR)/lib$(NAME).$(SHLIB_EXT)
STATIC_OUT := $(BUILD_DIR)/lib$(NAME).a
HEADER_OUT := $(BUILD_DIR)/$(NAME).h
WASM_OUT   := $(WASM_DIR)/$(NAME).wasm
LOADER_OUT := $(WASM_DIR)/$(NAME).js

.DEFAULT_GOAL := build

.PHONY: build test verify bench wasm cdylib staticlib install dist clean

build:
	@mkdir -p $(BUILD_DIR)
	$(CLACK) build src/main.cl --release -o $(BIN_OUT)

test:
	$(CLACK) test src/lib.cl

verify:
	$(CLACK) verify src/lib.cl
	$(CLACK) verify src/main.cl

bench: build
	"$(BIN_OUT)" --bench $(BENCH) --workers $(WORKERS) --repeats $(REPEATS)

cdylib:
	@mkdir -p $(BUILD_DIR)
	$(CLACK) build src/lib.cl --release --crate-type cdylib --emit-header $(HEADER_OUT) -o $(CDYLIB_OUT)

staticlib:
	@mkdir -p $(BUILD_DIR)
	$(CLACK) build src/lib.cl --release --crate-type staticlib --emit-header $(HEADER_OUT) -o $(STATIC_OUT)

wasm:
	@mkdir -p $(WASM_DIR)
	$(CLACK) build src/lib.cl --release --target $(WASM_TARGET) --crate-type cdylib --emit-loader $(LOADER_OUT) -o $(WASM_OUT)

install: build cdylib staticlib
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/lib" "$(DESTDIR)$(PREFIX)/include"
	install -m 0755 $(BIN_OUT) "$(DESTDIR)$(PREFIX)/bin/$(BIN)"
	install -m 0755 $(CDYLIB_OUT) "$(DESTDIR)$(PREFIX)/lib/lib$(NAME).$(SHLIB_EXT)"
	install -m 0644 $(STATIC_OUT) "$(DESTDIR)$(PREFIX)/lib/lib$(NAME).a"
	install -m 0644 $(HEADER_OUT) "$(DESTDIR)$(PREFIX)/include/$(NAME).h"

dist: build cdylib staticlib wasm
	@mkdir -p $(DIST_DIR)
	@stage="$(DIST_DIR)/$(NAME)-$(VERSION)-$(PLATFORM)"; \
	rm -rf "$$stage" "$$stage.tar.gz"; \
	mkdir -p "$$stage/bin" "$$stage/lib" "$$stage/include"; \
	cp $(BIN_OUT) "$$stage/bin/$(BIN)"; \
	cp $(CDYLIB_OUT) "$$stage/lib/lib$(NAME).$(SHLIB_EXT)"; \
	cp $(STATIC_OUT) "$$stage/lib/lib$(NAME).a"; \
	cp $(HEADER_OUT) "$$stage/include/$(NAME).h"; \
	cp LICENSE CHANGELOG.md "$$stage/"; \
	tar -czf "$$stage.tar.gz" -C $(DIST_DIR) "$(NAME)-$(VERSION)-$(PLATFORM)"; \
	rm -rf "$$stage"
	@wstage="$(DIST_DIR)/$(NAME)-$(VERSION)-wasm32"; \
	rm -rf "$$wstage" "$$wstage.tar.gz"; \
	mkdir -p "$$wstage"; \
	cp $(WASM_OUT) $(LOADER_OUT) $(WASM_DIR)/$(NAME).d.ts LICENSE "$$wstage/"; \
	tar -czf "$$wstage.tar.gz" -C $(DIST_DIR) "$(NAME)-$(VERSION)-wasm32"; \
	rm -rf "$$wstage"
	@cd $(DIST_DIR) && \
	if command -v shasum >/dev/null 2>&1; then \
		shasum -a 256 $(NAME)-$(VERSION)-$(PLATFORM).tar.gz $(NAME)-$(VERSION)-wasm32.tar.gz > SHA256SUMS.txt; \
	else \
		sha256sum $(NAME)-$(VERSION)-$(PLATFORM).tar.gz $(NAME)-$(VERSION)-wasm32.tar.gz > SHA256SUMS.txt; \
	fi
	@ls -lh $(DIST_DIR)

clean:
	rm -rf $(BUILD_DIR) $(DIST_DIR) .clack-out
