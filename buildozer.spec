[app]

# (str) Название приложения (отображается на Android)
title = Полимерные цепи

# (str) Уникальный идентификатор пакета
# Формат: org.example.appname  — НЕ меняйте после первой установки,
# иначе Android будет считать это другим приложением
package.name = polymer.sim
package.domain = org.example

# (str) Папка с исходниками ('.' = текущая)
source.dir = .

# (list) Расширения файлов, которые нужно включить в APK
source.include_exts = py,png,jpg,jpeg,kv,atlas,json,txt

# (str) Версия приложения (для Android)
version = 1.0

# (list) Зависимости Python.
# ВАЖНО: pygame-ce, а не pygame — оригинальный pygame не собирается под Android
requirements = python3, pygame-ce, numpy

# (str) Presplash-картинка (заставка при запуске), опционально
# presplash.filename = %(source.dir)s/presplash.png

# (str) Иконка приложения, опционально
# icon.filename = %(source.dir)s/icon.png

# (str) Ориентация экрана: portrait | landscape | all | sensor
# Симуляция лучше смотрится в landscape (альбомной)
orientation = landscape

# (bool) Полноэкранный режим (скрыть панель уведомлений Android)
fullscreen = 1

# (bool) Разрешить сохранение данных приложения
android.allow_backup = True

# (list) Разрешения Android.
# WRITE_EXTERNAL_STORAGE — для сохранения JSON/PNG в папку приложения
android.permissions = WRITE_EXTERNAL_STORAGE

# (list) Архитектуры процессора.
# arm64-v8a — современные телефоны (2017+)
# armeabi-v7a — старые 32-битные (добавьте, если нужна совместимость)
android.archs = arm64-v8a

# (int) Минимальная версия Android API (21 = Android 5.0, разумный минимум)
android.minapi = 21

# (int) Целевая версия Android API (34 = Android 14, актуально)
android.api = 34

# (int) Версия NDK (оставьте пустым, если не знаете — Buildozer выберет сам)
# android.ndk = 25b

# (int) SDK API по умолчанию
android.sdk = 24

# (bool) Использовать Android App Bundle (AAB) вместо APK
# false = обычный APK (проще для теста)
android.release_artifact = aab

# (str) Bootstrap для pygame — SDL2 (обязательно для pygame-ce)
p4a.bootstrap = sdl2

# (list) Дополнительные p4a-рецепты (Buildozer подтянет сам, но можно явно)
# p4a.requirements = 

# (str) Python-версия для сборки
# ОСТАВЬТЕ ПУСТЫМ: Buildozer выберет подходящую под рецепт pygame-ce
# Не указывайте 3.12 — под него нет готовых рецептов p4a
# p4a.python_version = 3

# (bool) Сжимать APK с помощью zopfli
android.no_compile_pyo = False
android.accept_sdk_license = True

# (bool) Использовать pip-кэш (ускоряет повторные сборки)
p4a.local_recipes = 

# (bool) Собрать с поддержкой отладки (нужно для logcat)
android.debug_artifact = apk

# ============================================================
# BUILD
# ============================================================
[buildozer]

# (int) Уровень логов: 0=тихо, 1=обычно, 2=подробно (рекомендуется)
log_level = 2

# (int) Предупреждения трактовать как ошибки? 0 = нет
warn_on_root = 1

# (str) Порт для adb-подключения
# adb.port = 5037

# (str) Папка для кэша Buildozer (по умолчанию ~/.buildozer)
# Оставьте пустым — пусть работает по умолчанию
# bin_dir = ./bin
