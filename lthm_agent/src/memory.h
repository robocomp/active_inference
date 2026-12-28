#pragma once
#include <QJsonObject>
#include <QJsonArray>
#include <QStringList>
#include <memory>
#include <optional>
#include <vector>

namespace lthm
{
struct Observation { QString node, tracker, room; QJsonObject metrics; };
using Rows = std::vector<QJsonObject>;

class Memory
{
public:
    Memory(QString path, int gap_ms, int group_ms);
    ~Memory();
    Rows observe(qint64 ms, const std::vector<Observation>& people);
    void ingestShadow(const QJsonArray& rows);
    QJsonArray shadowPriors(qint64 now);
    Rows shadowSamples(qint64 encounter);
    Rows list(const QString& table);
    Rows samples(qint64 id, bool by_profile);
    Rows bones(qint64 profile, qint64 exclude = 0);
    Rows atlas(qint64 profile);
    QJsonObject identify(qint64 encounter, bool appearance=true, bool colour=true);
    Rows currentIdentities(qint64 now);
    Rows history(qint64 profile);
    QJsonObject edit(const QStringList& args);
private:
    struct Store;
    std::unique_ptr<Store> store;
};

void print_rows(const Rows& rows);
}
