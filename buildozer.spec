[app]

title = Полимерные цепи
package.name = polymersim
package.domain = org.example
source.dir = .
source.include_exts = py,png,jpg,jpeg,kv,atlas,json,txt
version = 1.0

requirements = python3, pygame-ce, numpy

orientation = landscape
fullscreen = 1

android.allow_backup = True
android.permissions = WRITE_EXTERNAL_STORAGE
android.archs = arm64-v8a

# Минимальный API 24 обязателен для сборки numpy
android.minapi = 24
android.api = 34
android.ndk = 25b
android.build_tools = 34.0.0

p4a.bootstrap = sdl2
android.accept_sdk_license = True
android.no_compile_pyo = False
android.debug_artifact = apk
android.release_artifact = aab

[buildozer]
log_level = 2
warn_on_root = 0
