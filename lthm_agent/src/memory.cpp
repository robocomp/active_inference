#include <set>
#include "memory.h"
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QSqlDatabase>
#include <QSqlError>
#include <QSqlQuery>
#include <QSqlRecord>
#include <QUuid>
#include <iostream>
#include <map>
#include <sys/stat.h>

namespace lthm
{
void print_rows(const Rows& rows)
{
    for (const auto& row : rows)
        std::cout << QJsonDocument(row).toJson(QJsonDocument::Compact).constData() << std::endl;
}

struct Memory::Store
{
    struct Visit { qint64 id, last; QString room; };
    struct Pair { qint64 start; bool sent; };
    using Key = std::pair<QString,QString>;
    using Members = std::pair<qint64,qint64>;
    std::map<Key,Visit> active;
    std::map<Members,Pair> pairs;
    int gap, dwell;
    qint64 previous = -1;
    QString session = QUuid::createUuid().toString(QUuid::Id128);
    QSqlDatabase db = QSqlDatabase::addDatabase("QSQLITE", session);

    ~Store()
    {
        db = {};
        QSqlDatabase::removeDatabase(session);
    }

    QSqlQuery run(const QString& sql, const QVariantList& args = {})
    {
        QSqlQuery q(db);
        if (!q.prepare(sql)) throw std::runtime_error(q.lastError().text().toStdString());
        for (const auto& value : args) q.addBindValue(value);
        if (!q.exec()) throw std::runtime_error(q.lastError().text().toStdString());
        return q;
    }

    Rows query(const QString& sql, const QVariantList& args = {})
    {
        Rows result;
        auto q = run(sql, args);
        const auto record = q.record();
        while (q.next())
        {
            QJsonObject row;
            for (int i=0; i<record.count(); ++i)
                row[record.fieldName(i)] = q.isNull(i) ? QJsonValue(QJsonValue::Null) : QJsonValue::fromVariant(q.value(i));
            result.push_back(row);
        }
        return result;
    }

    template<class F> void transaction(F work)
    {
        run("BEGIN IMMEDIATE");
        try { work(); run("COMMIT"); }
        catch (...) { db.rollback(); throw; }
    }
};

Memory::~Memory() = default;

Memory::Memory(QString path, int gap_ms, int group_ms) : store(std::make_unique<Store>())
{
    auto& s = *store;
    if (gap_ms <= 0 || group_ms < 0) throw std::invalid_argument("Invalid memory timings");
    s.gap = gap_ms;
    s.dwell = group_ms;
    if (path.isEmpty()) path = QDir::homePath() + "/.local/state/cortex/lthm.sqlite";
    const auto mask = umask(0077);
    QDir().mkpath(QFileInfo(path).absolutePath());
    s.db.setDatabaseName(path);
    s.db.setConnectOptions("QSQLITE_BUSY_TIMEOUT=5000");
    const bool opened = s.db.open();
    umask(mask);
    if (!opened) throw std::runtime_error(s.db.lastError().text().toStdString());
    const QString schema = R"SQL(

            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS profiles(
                id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS encounters(
                id INTEGER PRIMARY KEY, session TEXT, node TEXT, tracker TEXT,
                room TEXT, first_ms INTEGER, last_ms INTEGER,
                profile INTEGER REFERENCES profiles);
            CREATE TABLE IF NOT EXISTS observations(
                id INTEGER PRIMARY KEY, encounter INTEGER NOT NULL REFERENCES encounters,
                stamp_ms INTEGER NOT NULL, frame INTEGER, generation INTEGER,
                confidence REAL, uncertainty REAL, energy REAL,
                x_m REAL, y_m REAL, z_m REAL, right_knee_deg REAL, left_knee_deg REAL, torso_deg REAL);
            CREATE TABLE IF NOT EXISTS recognition(
                sample INTEGER PRIMARY KEY REFERENCES observations, posture TEXT, motion TEXT, speed_mps REAL);
            CREATE INDEX IF NOT EXISTS samples_by_visit ON observations(encounter,stamp_ms);
            CREATE TABLE IF NOT EXISTS edits(
                stamp INTEGER, operation TEXT, profile INTEGER, encounter INTEGER, name TEXT);
            CREATE TABLE IF NOT EXISTS surprises(
                id INTEGER PRIMARY KEY, stamp INTEGER, room TEXT, a INTEGER, b INTEGER,
                UNIQUE(a,b));
    )SQL";
    for (const auto& stmt : schema.trimmed().split(';', Qt::SkipEmptyParts)) s.run(stmt);
}

Rows Memory::observe(qint64 ms, const std::vector<Observation>& people)
{
    auto& s = *store;
    if (ms < s.previous) throw std::invalid_argument("Observation time moved backwards");
    auto active = s.active;
    std::erase_if(active, [&](const auto& item){ return ms - item.second.last > s.gap; });
    std::map<Store::Members,Store::Pair> pairs;
    std::map<QString,std::set<qint64>> rooms;
    Rows events;
    s.transaction([&]{
        for (const auto& p : people)
        {
            auto& visit = active[{p.node,p.tracker}];
            if (!visit.id || visit.room != p.room)
            {
                auto q = s.run("INSERT INTO encounters(session,node,tracker,room,first_ms,last_ms) VALUES(?,?,?,?,?,?)",
                               {s.session,p.node,p.tracker,p.room,ms,ms});
                visit = {q.lastInsertId().toLongLong(),ms,p.room};
            }
            else
            {
                s.run("UPDATE encounters SET last_ms=? WHERE id=?", {ms,visit.id});
                visit.last = ms;
            }
            QVariantList values{visit.id,ms};
            for (const auto key : {"frame","generation","confidence","uncertainty","energy",
                                   "x_m","y_m","z_m","right_knee_deg","left_knee_deg","torso_deg"})
            {
                const auto v = p.metrics.value(key);
                values << (v.isDouble() ? v.toVariant() : QVariant{});
            }
            auto sample = s.run("INSERT INTO observations(encounter,stamp_ms,frame,generation,confidence,"
                  "uncertainty,energy,x_m,y_m,z_m,right_knee_deg,left_knee_deg,torso_deg)"
                  " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", values);
            if (p.metrics.contains("posture") || p.metrics.contains("motion"))
                s.run("INSERT INTO recognition VALUES(?,?,?,?)", {sample.lastInsertId(),
                      p.metrics["posture"].toVariant(),p.metrics["motion"].toVariant(),
                      p.metrics["speed_mps"].toVariant()});
            if (!p.room.isEmpty()) rooms[p.room].insert(visit.id);
        }
        for (const auto& [room,ids] : rooms)
            for (auto a : ids)
                for (auto b : ids)
                {
                    if (a >= b) continue;
                    Store::Members key{a,b};
                    auto old = s.pairs.find(key);
                    auto state = old == s.pairs.end() ? Store::Pair{ms,false} : old->second;
                    if (!state.sent && ms - state.start >= s.dwell)
                    {
                        auto q = s.run("INSERT OR IGNORE INTO surprises(stamp,room,a,b) VALUES(?,?,?,?)",
                                       {ms,room,a,b});
                        if (q.numRowsAffected())
                            events.push_back({{"kind","co_presence"},{"id",q.lastInsertId().toLongLong()},
                                {"room",room},{"stamp",ms},{"encounters",QJsonArray{a,b}}});
                        state.sent = true;
                    }
                    pairs.emplace(key,state);
                }
    });
    s.active.swap(active);
    s.pairs.swap(pairs);
    s.previous = ms;
    return events;
}

Rows Memory::list(const QString& table)
{
    if (!QStringList{"profiles","edits","encounters","surprises"}.contains(table))
        throw std::invalid_argument("Unknown table");
    if (table == "encounters")
        return store->query("SELECT e.*,last_ms-first_ms AS span_ms,count(o.id) AS samples,"
                            "count(o.x_m) AS positions FROM encounters e LEFT JOIN observations o "
                            "ON e.id=o.encounter GROUP BY e.id ORDER BY e.id");
    return store->query("SELECT * FROM " + table);
}

Rows Memory::samples(qint64 id, bool by_profile)
{
    // Join at read time so correcting identity immediately changes the profile path.
    const QString where = by_profile ? "e.profile=?" : "e.id=?";
    return store->query("SELECT e.room,e.profile,o.*,r.posture,r.motion,r.speed_mps FROM encounters e JOIN observations o "
                        "ON e.id=o.encounter LEFT JOIN recognition r ON r.sample=o.id WHERE " + where + " ORDER BY o.stamp_ms,o.id", {id});
}

Rows Memory::history(qint64 profile)
{
    auto rows = store->query("SELECT * FROM encounters WHERE profile=? ORDER BY first_ms", {profile});
    auto counts = store->query(R"SQL(

            WITH visits AS (
                SELECT DISTINCT room, date(first_ms/1000,'unixepoch','localtime') day,
                    CAST(strftime('%H',first_ms/1000,'unixepoch','localtime') AS INTEGER) hour
                FROM encounters WHERE profile=? AND room IS NOT NULL AND last_ms>first_ms
            )
            SELECT room, hour, count(*) days,
                (SELECT count(DISTINCT day) FROM visits w WHERE w.hour=v.hour) observed_days
            FROM visits v GROUP BY room,hour ORDER BY days DESC,room,hour
    )SQL", {profile});
    rows.insert(rows.end(), counts.begin(), counts.end());
    return rows;
}

QJsonObject Memory::edit(const QStringList& args)
{
    const auto op = args.value(0);
    QVariant profile, encounter, name;
    auto id = [&](int pos){
        auto n = args.value(pos).toLongLong();
        if (n <= 0) throw std::invalid_argument("Expected a positive ID");
        return n;
    };
    store->transaction([&]{
        if ((op == "create" && args.size()==2) || (op == "rename" && args.size()==3))
        {
            name = args.last().trimmed();
            if (name.toString().isEmpty()) throw std::invalid_argument("Empty name");
            if (op == "create")
                profile = store->run("INSERT INTO profiles(name) VALUES(?)", {name}).lastInsertId();
            else
            {
                profile = id(1);
                if (!store->run("UPDATE profiles SET name=? WHERE id=?", {name,profile}).numRowsAffected())
                    throw std::invalid_argument("Unknown profile");
            }
        }
        else if ((op == "link" && args.size()==3) || (op == "unlink" && args.size()==2))
        {
            encounter = id(1);
            if (op == "link") profile = id(2);
            if (!store->run("UPDATE encounters SET profile=? WHERE id=?", {profile,encounter}).numRowsAffected())
                throw std::invalid_argument("Unknown encounter");
        }
        else throw std::invalid_argument("Expected create NAME, rename ID NAME, link ENCOUNTER PROFILE or unlink ENCOUNTER");
        store->run("INSERT INTO edits VALUES(unixepoch(),?,?,?,?)", {op,profile,encounter,name});
    });
    return {{"profile",QJsonValue::fromVariant(profile)}};
}
}
