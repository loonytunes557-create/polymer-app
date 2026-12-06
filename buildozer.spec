[app]

# (str) Название приложения (отображается на Android)
title = Полимерные цепи

# (str) Уникальный идентификатор пакета (БЕЗ точек в package.name)
package.name = polymersim
package.domain = org.example

# (str) Папка с исходниками ('.' = текущая)
source.dir = .

# (list) Расширения файлов, которые нужно включить в APK
source.include_exts = py,png,jpg,jpeg,kv,atlas,json,txt

# (str) Версия приложения (для Android)
version = 1.0

# (list) Зависимости Python
requirements = python3, pygame-ce, numpy

# (str) Ориентация экрана: portrait | landscape | all | sensor
orientation = landscape

# (bool) Полноэкранный режим (скрыть панель уведомлений Android)
fullscreen = 1

# (bool) Разрешить сохранение данных приложения
android.allow_backup = True

# (list) Разрешения Android
android.permissions = WRITE_EXTERNAL_STORAGE

# (list) Архитектуры процессора
android.archs = arm64-v8a

# (int) Минимальная версия Android API
android.minapi = 21

# (int) Целевая версия Android API
android.api = 34

# (str) Версия Build-Tools (фиксируем стабильную, чтобы не искал 38.0.0rc1)
android.build_tools = 34.0.0

# (str) Bootstrap для pygame — SDL2
p4a.bootstrap = sdl2

# (bool) Принять лицензии Android SDK автоматически
android.accept_sdk_license = True

# (bool) Сжимать APK с помощью zopfli
android.no_compile_pyo = False

# (str) Формат отладочной сборки
android.debug_artifact = apk

# (str) Формат релизной сборки
android.release_artifact = aab

# ============================================================
# BUILD
# ============================================================
[buildozer]

# (int) Уровень логов: 0=тихо, 1=обычно, 2=подробно
log_level = 2

# (int) Предупреждения трактовать как ошибки? 0 = нет
warn_on_root = 0
