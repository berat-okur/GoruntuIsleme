cmake_minimum_required(VERSION 3.10)
project(GoruntuIsleme)

set(CMAKE_CXX_STANDARD 17)

# Homebrew ile kurulan OpenCV'yi bul
find_package(OpenCV REQUIRED)

# Proje içindeki tüm main.cpp dosyalarını bul (alt klasörler dahil)
file(GLOB_RECURSE SOURCES "main.cpp")

foreach(SOURCE ${SOURCES})
    # build veya gizli klasörleri atla
    # Proje kokune gore goreli yolu al (ornek: Hafta10/gorev_1/main.cpp)
    file(RELATIVE_PATH REL_PATH ${CMAKE_CURRENT_SOURCE_DIR} ${SOURCE})

    # build klasorlerini ve gizli klasorleri (.vscode, .git gibi) atla.
    # Not: Eski "\\." kosulu her yoldaki noktayla (main.cpp) eslesiyor ve tum dosyalari atliyordu.
    if(REL_PATH MATCHES "(^|/)build/" OR REL_PATH MATCHES "(^|/)\\.")
        continue()
    endif()

    # main.cpp'nin bulunduğu klasörün adını hedef (executable) adı yap
    # Hedef adini klasor yolundan uret (Hafta10/gorev_1 -> Hafta10_gorev_1).
    # Sadece klasor adi kullanilirsa farkli haftalardaki gorev_1 klasorleri cakisir.
    get_filename_component(REL_DIR ${REL_PATH} DIRECTORY)
    string(REPLACE "/" "_" TARGET_NAME ${REL_DIR})

    # Hedef oluştur ve kütüphaneleri bağla
    add_executable(${TARGET_NAME} ${SOURCE})
    target_link_libraries(${TARGET_NAME} ${OpenCV_LIBS})
endforeach()
