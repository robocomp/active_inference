// The chat window comes back at the size the person left it, with or without the canvas open (chat_window.cpp).
// Never mapped on screen (WA_DontShowOnScreen; the offscreen platform crashes flushing the canvas's GL widget), settings in a private XDG_CONFIG_HOME. Build+run: tests/run_tests.sh
#include "../src/chat_window.h"

#include <cassert>
#include <cstdlib>
#include <print>

#include <QApplication>
#include <QDir>
#include <QScreen>
#include <QSettings>
#include <QSplitter>
#include <QTemporaryDir>
#include <QTextBrowser>

namespace
{
int closed_width(QWidget& w)
{
    w.close();
    QApplication::processEvents();
    return w.width();
}
}   // namespace

int main(int argc, char** argv)
{
    QTemporaryDir cfg;
    setenv("XDG_CONFIG_HOME", cfg.path().toUtf8().constData(), 1);
    QApplication app(argc, argv);
    // A display with no monitor on it (screen off, the person away: xrandr lists 0 monitors) reports one screen of
    // size 0x0. restoreGeometry() then refuses every saved geometry, so the questions below cannot be asked here.
    if (const auto* sc = QGuiApplication::primaryScreen(); sc == nullptr or sc->availableGeometry().isEmpty())
    {
        std::println("test_chat_window: skipped (no monitor on this display)");
        return 0;
    }
    int checks = 0;

    // ── closed with the canvas open: it reopens at that size, the canvas inside it, not added once more ─────────
    int left_w = 0, left_h = 0;
    {
        rc::chat::ChatWindow w({});
        w.setAttribute(Qt::WA_DontShowOnScreen);
        w.show();
        w.show_canvas();
        w.resize(1500, 700);   // the person's size, canvas included
        QApplication::processEvents();
        left_w = w.width();
        left_h = w.height();
        // closing does not resize the window: a resize there reaches the window manager after the geometry is saved
        assert(closed_width(w) == left_w); ++checks;
    }
    {
        rc::chat::ChatWindow w({});
        w.setAttribute(Qt::WA_DontShowOnScreen);
        w.show();
        w.show_canvas();       // the session opens it at every start
        QApplication::processEvents();
        assert(w.width() == left_w and w.height() == left_h); ++checks;
        assert(w.canvas_visible()); ++checks;
        w.hide_canvas();       // closing the canvas still gives its width back
        QApplication::processEvents();
        assert(w.width() < left_w); ++checks;
        w.resize(800, 600);    // the person's size, no canvas
        QApplication::processEvents();
        left_w = w.width();
        left_h = w.height();
        assert(closed_width(w) == left_w); ++checks;
    }
    // ── closed without the canvas: it reopens at that size, and opening the canvas widens it ─────────────────────
    {
        rc::chat::ChatWindow w({});
        w.setAttribute(Qt::WA_DontShowOnScreen);
        w.show();
        QApplication::processEvents();
        assert(w.width() == left_w and w.height() == left_h); ++checks;
        w.show_canvas();
        QApplication::processEvents();
        assert(w.width() > left_w); ++checks;
    }
    // ── the saved canvas is nearly as wide as the window (live 12-28: 791 in 814): the text stays readable ───────
    {
        rc::chat::ChatWindow w({});
        w.setAttribute(Qt::WA_DontShowOnScreen);
        w.show();
        w.show_canvas();
        w.resize(814, 600);
        QApplication::processEvents();
        closed_width(w);
    }
    {
        QSettings settings(QStringLiteral("RoboComp"), QStringLiteral("language_agent"));
        settings.setValue(QStringLiteral("chat_window/canvas_width"), 791);
        settings.setValue(QStringLiteral("chat_window/canvas_open"), true);
        settings.sync();
        rc::chat::ChatWindow w({});
        w.setAttribute(Qt::WA_DontShowOnScreen);
        w.show();
        w.show_canvas();
        QApplication::processEvents();
        // a collapsed pane keeps its nominal width off screen: the splitter knows what is really shown
        auto* split = w.findChild<QSplitter*>();
        const int readable = w.findChild<QTextBrowser*>()->minimumWidth();
        assert(split->sizes().front() >= readable); ++checks;
        split->setSizes({0, w.width()});       // dragging the handle to the edge does not hide it either
        QApplication::processEvents();
        assert(split->sizes().front() >= readable); ++checks;
        w.close();
    }
    {   // the window is narrower than the canvas it is told to hold
        QSettings settings(QStringLiteral("RoboComp"), QStringLiteral("language_agent"));
        settings.setValue(QStringLiteral("chat_window/canvas_width"), 1200);
        settings.sync();
        rc::chat::ChatWindow w({});
        w.setAttribute(Qt::WA_DontShowOnScreen);
        w.show();
        w.show_canvas();
        QApplication::processEvents();
        assert(w.findChild<QSplitter*>()->sizes().front() >= w.findChild<QTextBrowser*>()->minimumWidth()); ++checks;
    }
    std::println("test_chat_window: {} checks passed", checks);
}
