// Copyright © 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef AOTRITON_V2_API_PON_H
#define AOTRITON_V2_API_PON_H

#include <aotriton/config.h>

#include <cstdint>
#include <optional>
#include <string_view>

namespace AOTRITON_NS {

// A borrowed, read-only view over a ';'-separated 'k=v' PON (Plain / Python
// Object Notation) string, as python/utils/pon.py's `render_pon` writes it.
// Holds no storage and never allocates: the text is the compiled-in packed
// string, so never build one over a temporary std::string. `cat` views a
// string kept in two pieces (a flyc kernel's arch-common and hsaco-specific
// knobs); lookups scan the first piece, then the second.
//
// Values are Python reprs (0, -1, True, False, None, 'auto'); a string is
// single-quoted with nothing escaped, so get_str strips one quote each side.
// Parsing never reads past a view (std::from_chars only): views are not
// NUL-terminated. "None" means "not computed for this image" and is a miss
// for every accessor, contains() and find() included.
//
// Every getter has two forms: get_int(key) returns an optional the caller must
// check, get_int(key, dflt) a value with the caller's fallback. Neither aborts.
class Pon {
public:
  constexpr explicit Pon(std::string_view text = {}) noexcept : text_(text) {}
  // The PON string `first;second`, viewed in place.
  static constexpr Pon cat(std::string_view first, std::string_view second) noexcept {
    Pon p(first);
    p.rest_ = second;
    return p;
  }

  bool contains(std::string_view key) const noexcept;
  std::optional<std::string_view> find(std::string_view key) const noexcept;

  // Empty on a missing key, "None", an unparsable value or a range error.
  std::optional<int64_t>          get_int (std::string_view key) const noexcept;
  std::optional<bool>             get_bool(std::string_view key) const noexcept;
  std::optional<std::string_view> get_str (std::string_view key) const noexcept;

  // The same, with the caller's fallback for each of those cases.
  int64_t          get_int (std::string_view key, int64_t dflt) const noexcept;
  bool             get_bool(std::string_view key, bool dflt) const noexcept;
  std::string_view get_str (std::string_view key, std::string_view dflt) const noexcept;

private:
  std::optional<std::string_view> lookup(std::string_view key) const noexcept;

  std::string_view text_;
  std::string_view rest_;  // the second piece of `cat`; empty otherwise
};

}

#endif
