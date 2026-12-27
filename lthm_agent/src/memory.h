#pragma once
#include <QJsonObject>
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
    Rows list(const QString& table);
    Rows samples(qint64 id, bool by_profile);
    Rows history(qint64 profile);
    QJsonObject edit(const QStringList& args);
private:
    struct Store;
    std::unique_ptr<Store> store;
};

void print_rows(const Rows& rows);
}
