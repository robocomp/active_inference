#pragma once
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>

// Local, replaceable snapshots. Neither side writes shadow results into working memory.
namespace rc::shadow {
inline QString directory()
{
    return qEnvironmentVariable("CORTEX_HUMAN_SHADOW_DIR",
        QDir::homePath()+"/.local/state/cortex/human-shadow");
}
inline bool write(const QString &name, const QJsonArray &rows)
{
    if (!QDir().mkpath(directory())) return false;
    QSaveFile f(directory()+"/"+name+".json");
    if (!f.open(QIODevice::WriteOnly) ||
        !f.setPermissions(QFile::ReadOwner|QFile::WriteOwner)) return false;
    const auto bytes=QJsonDocument(QJsonObject{{"written",QDateTime::currentMSecsSinceEpoch()},
                                               {"rows",rows}}).toJson(QJsonDocument::Compact);
    return f.write(bytes)==bytes.size() && f.commit();
}
inline QJsonArray read(const QString &name)
{
    QFile f(directory()+"/"+name+".json");
    if (!f.open(QIODevice::ReadOnly) || f.size()>4000000) return {};
    auto obj=QJsonDocument::fromJson(f.readAll()).object();
    const auto age=QDateTime::currentMSecsSinceEpoch()-obj["written"].toInteger();
    return age>=0 && age<2000 ? obj["rows"].toArray() : QJsonArray{};
}
}
