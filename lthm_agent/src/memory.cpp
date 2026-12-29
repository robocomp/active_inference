#include "appearance.h"
#include <cstring>
#include <cmath>
#include <algorithm>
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
    struct Capture { qint64 visit,stamp; int frame; };
    std::map<Key,std::vector<Capture>> pending;
    std::map<Key,qint64> latest;
    bool shadowReady=false;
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

    std::vector<View> views(qint64 encounter, qint64 profile=0)
    {
        auto q = profile ? run(R"SQL(
            SELECT v.id,v.stamp,v.quality,v.descriptor,c.hist FROM dino_s16 v LEFT JOIN regional_hs c ON c.view_id=v.id
            JOIN encounters e ON e.id=v.encounter JOIN encounters probe ON probe.id=?
            WHERE e.profile=? AND NOT (e.session=probe.session AND e.node=probe.node
                AND e.tracker=probe.tracker)
            ORDER BY v.stamp DESC,v.id DESC LIMIT 24
        )SQL",{encounter,profile}) :
            run("SELECT id,stamp,quality,descriptor,hist FROM dino_s16 LEFT JOIN regional_hs ON view_id=id WHERE encounter=?", {encounter});
        std::vector<View> out;
        while (q.next())
        {
            View v{q.value(0).toLongLong(),q.value(1).toLongLong(),q.value(2).toDouble(),{}};
            const auto data=q.value(3).toByteArray();
            if (data.size()!=sizeof(Descriptor)) continue;
            std::memcpy(v.embedding.data(),data.constData(),sizeof(Descriptor));
            const auto hist=q.value(4).toByteArray();
            if (hist.size()==sizeof(Regions))
                std::memcpy(v.regions.data(),hist.constData(),sizeof(Regions));
            if (std::abs(cosine(v.embedding,v.embedding)-1)<.01) out.push_back(v);
        }
        return out;
    }

    void storeView(qint64 encounter, const View& view)
    {
        const auto old=views(encounter);
        const View* replace=nullptr;
        double best=.96;
        for (const auto& v : old)
            if (const double sim=cosine(view.embedding,v.embedding); sim>=best)
            {
                replace=&v;
                best=sim;
            }
        if (!replace && old.size()>=8)
            replace=&*std::ranges::min_element(old,{},&View::quality);
        if (replace)
        {
            const int prior=coverage(replace->regions), incoming=coverage(view.regions);
            const bool addsCoverage = prior!=incoming && (incoming & prior)==prior;
            if (replace->quality>=view.quality && !addsCoverage) return;
            run("DELETE FROM dino_s16 WHERE id=?", {replace->id});
        }
        const QByteArray data(reinterpret_cast<const char*>(view.embedding.data()),sizeof(Descriptor));
        auto inserted=run("INSERT INTO dino_s16(encounter,stamp,quality,descriptor) VALUES(?,?,?,?)",
            {encounter,view.stamp,view.quality,data});
        if (const int mask=coverage(view.regions))
            run("INSERT INTO regional_hs(view_id,mask,hist) VALUES(?,?,?)",
                {inserted.lastInsertId(),mask,QByteArray(reinterpret_cast<const char*>(view.regions.data()),sizeof(Regions))});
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
            CREATE TABLE IF NOT EXISTS dino_s16(
                id INTEGER PRIMARY KEY, encounter INTEGER NOT NULL REFERENCES encounters,
                stamp INTEGER NOT NULL, quality REAL NOT NULL, descriptor BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS regional_hs(
                view_id INTEGER PRIMARY KEY REFERENCES dino_s16(id) ON DELETE CASCADE,
                mask INTEGER NOT NULL, hist BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS views_by_visit ON dino_s16(encounter);
            CREATE TABLE IF NOT EXISTS bones(
                encounter INTEGER REFERENCES encounters, segment INTEGER, metres REAL NOT NULL,
                PRIMARY KEY(encounter, segment));
            CREATE INDEX IF NOT EXISTS encounters_by_profile ON encounters(profile);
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
            if (auto view=viewFromObservation(ms,p.metrics)) s.storeView(visit.id,*view);
            // The producer sends a smoothed estimate, not independent samples.
            const auto lengths = p.metrics["bones_m"].toArray();
            if (lengths.size() == 7)
                for (int i=0; i<7; ++i)
                {
                    const double v = lengths[i].toDouble();
                    if (v > .05 && v < 1.2)
                        s.run("INSERT OR REPLACE INTO bones VALUES(?,?,?)", {visit.id,i,v});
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
    std::erase_if(s.pending,[&](const auto &it){return !s.active.contains(it.first);});
    std::erase_if(s.latest,[&](const auto &it){return !s.active.contains(it.first);});
    for (const auto &p:people) {
        const auto stamp=p.metrics["capture_ms"].toInteger();
        if (stamp<=0) continue;
        Store::Key key{p.node,p.tracker};
        auto &q=s.pending[key];
        if (!q.empty() && q.back().visit!=s.active.at(key).id) q.clear();
        q.push_back({s.active.at(key).id,stamp,p.metrics["frame"].toInt(-1)});
        if (q.size()>32) q.erase(q.begin());
        s.latest[key]=stamp;
    }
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

namespace lthm
{
Rows Memory::bones(qint64 profile, qint64 exclude)
{
    // One vote per tracked person per session, even across room boundaries.
    auto rows = store->query(R"SQL(
        WITH measures AS (
            SELECT b.segment,b.metres,row_number() OVER (
                PARTITION BY e.session,e.node,e.tracker,b.segment ORDER BY e.last_ms DESC,e.id DESC
            ) AS rank
            FROM bones b JOIN encounters e ON e.id=b.encounter
            WHERE e.profile=? AND NOT EXISTS (
                SELECT 1 FROM encounters q WHERE q.id=? AND q.session=e.session
                AND q.node=e.node AND q.tracker=e.tracker)
        )
        SELECT segment,avg(metres) AS mean_m,count(*) AS tracks,
               avg(metres*metres)-avg(metres)*avg(metres) AS variance
        FROM measures WHERE rank=1 GROUP BY segment ORDER BY segment
    )SQL",{profile,exclude});
    static const QStringList names{"upper_arm","forearm","thigh","calf","shoulder_width","hip_width","torso"};
    for (auto& row : rows)
    {
        row["name"] = names.at(row["segment"].toInt());
        row["sd_m"] = std::sqrt(std::max(0.,row.take("variance").toDouble()));
    }
    return rows;
}

Rows Memory::atlas(qint64 profile)
{
    return store->query("SELECT v.encounter,v.stamp,v.quality,coalesce(c.mask,0) AS region_mask FROM dino_s16 v LEFT JOIN regional_hs c ON c.view_id=v.id "
                        "JOIN encounters e ON e.id=v.encounter WHERE e.profile=? "
                        "ORDER BY v.stamp DESC,v.id DESC LIMIT 24",{profile});
}

QJsonObject Memory::identify(qint64 encounter, bool appearance, bool colour)
{
    auto query = store->query("SELECT profile FROM encounters WHERE id=?", {encounter});
    if (query.empty()) throw std::invalid_argument("Unknown encounter");
    std::map<int,double> observed;
    for (const auto& b : store->query("SELECT segment,metres FROM bones WHERE encounter=?", {encounter}))
        observed[b["segment"].toInt()] = b["metres"].toDouble();

    // Composite likelihood ratio for same vs different person. The noise floor
    // and broad between-person spread are engineering priors in metres.
    const auto probe = appearance ? store->views(encounter) : std::vector<View>{};
    Rows candidates;
    for (auto profile : list("profiles"))
    {
        double logRatio = 0;
        int n = 0;
        for (const auto& bone : bones(profile["id"].toInteger(),encounter))
        {
            auto it = observed.find(bone["segment"].toInt());
            if (it == observed.end()) continue;
            const double mean = bone["mean_m"].toDouble();
            const double diff = it->second - mean;
            const double floor = .015 + .025*mean;
            const double within = std::hypot(floor,bone["sd_m"].toDouble());
            const double across = std::hypot(within,.15*mean);
            logRatio += std::log(across/within) -
                        .5*diff*diff*(1/(within*within)-1/(across*across));
            ++n;
        }
        // Shadow scoring only. Use one match per probe view, not one vote per
        // image pair. A changed outfit is weak negative evidence.
        double visual=0, regional=0;
        if (!probe.empty())
        {
            const auto gallery=store->views(encounter,profile["id"].toInteger());
            if (!gallery.empty())
            {
                double sum=0;
                std::array<double,3> similarities{};
                std::array<int,3> counts{};
                for (const auto& v : probe)
                {
                    const View* nearest=nullptr;
                    double best=-2;
                    for (const auto& other : gallery)
                        if (const double sim=cosine(v.embedding,other.embedding); sim>best)
                        {
                            nearest=&other;
                            best=sim;
                        }
                    const double age=std::abs(double(v.stamp)-nearest->stamp)/86400000.;
                    const double weight=std::min(v.quality,nearest->quality)*std::exp(-age/7.);
                    visual += weight*std::clamp((best-.8)*14.,-1.5,2.5);
                    // Compare only like regions on the DINO-selected exemplar.
                    // Footwear is an ankle proxy, so its contribution is smaller.
                    const int shared=coverage(v.regions)&coverage(nearest->regions);
                    constexpr double importance[]{.45,.4,.15};
                    for (int r=0;colour && r<3;++r)
                        if (shared & (1<<r))
                        {
                            const auto& h=v.regions[r];
                            const double sim=std::inner_product(h.begin(),h.end(),nearest->regions[r].begin(),0.);
                            similarities[r]+=sim;
                            ++counts[r];
                            regional+=importance[r]*std::min(v.quality,nearest->quality)*
                                      std::exp(-age)*std::clamp(2.*sim-1.,-1.,1.);
                        }
                    sum+=best;
                }
                regional/=probe.size();
                const char* keys[]{"upper_hs","lower_hs","footwear_hs"};
                for (int r=0;r<3;++r)
                    if (counts[r]) profile[keys[r]]=similarities[r]/counts[r];
                if (colour) profile["colour_log_weight"]=regional;
                visual/=probe.size();
                profile["appearance_cosine"]=sum/probe.size();
                profile["appearance_log_weight"]=visual;
            }
        }
        if (n < 5 && !profile.contains("appearance_cosine")) continue;
        profile["shared_segments"] = n;
        // Temper correlated limb dimensions. Never multiply across frames.
        profile["weight"] = std::exp((n>=5 ? .5*logRatio : 0.)+visual+regional);
        candidates.push_back(profile);
    }
    // Equal prior mass for unknown and the entire eligible gallery.
    double unknown = std::max<size_t>(1,candidates.size());
    double total = unknown;
    for (const auto& c : candidates) total += c["weight"].toDouble();
    std::ranges::sort(candidates,[](const auto& a,const auto& b){
        return a["weight"].toDouble()>b["weight"].toDouble();
    });
    QJsonArray ranked;
    QJsonValue suggestion(QJsonValue::Null);
    for (auto& c : candidates)
    {
        const double probability = c.take("weight").toDouble()/total;
        c["probability"] = probability;
        if (probability >= .85) suggestion = c["id"];
        ranked.append(c);
    }
    return {{"kind","identity"},{"shadow",true},{"encounter",encounter},{"confirmed",query.front()["profile"]},
            {"unknown_probability",unknown/total},{"candidates",ranked},{"suggestion",suggestion}};
}

Rows Memory::currentIdentities(qint64 now)
{
    Rows rows;
    for (auto& [key,visit] : store->active)
        if (now-visit.last <= store->gap)
            rows.push_back(identify(visit.id));
    return rows;
}
}

namespace lthm {
void Memory::ingestShadow(const QJsonArray &rows)
{
    auto &s=*store;
    if (!s.shadowReady) {
        s.run("CREATE TABLE IF NOT EXISTS shadow_fits("
              "encounter INTEGER REFERENCES encounters, capture INTEGER, frame INTEGER,"
              "report TEXT, PRIMARY KEY(encounter,capture,frame))");
        s.run("CREATE TABLE IF NOT EXISTS shadow_lengths("
              "encounter INTEGER REFERENCES encounters, segment INTEGER, metres REAL,"
              "capture INTEGER, PRIMARY KEY(encounter,segment))");
        s.shadowReady=true;
    }
    for (auto v:rows) {
        auto row=v.toObject();
        Store::Key key{row["node"].toString(),QString::number(row["tracker"].toInt(-1))};
        auto it=s.pending.find(key);
        if (it==s.pending.end()) continue;
        auto &q=it->second;
        auto match=std::find_if(q.begin(),q.end(),[&](const auto &c){
            return c.frame>=0 && c.frame==row["frame"].toInt(-1) && c.stamp==row["stamp"].toInteger()
                && c.visit==s.active.at(key).id;
        });
        if (match==q.end()) continue;
        const auto [visit,stamp,frame]=*match;
        row.remove("pose"); // Retain comparisons, not a second archive of joint coordinates.
        s.transaction([&]{
            s.run("INSERT OR IGNORE INTO shadow_fits VALUES(?,?,?,?)",
                {visit,stamp,frame,QString::fromUtf8(QJsonDocument(row).toJson(QJsonDocument::Compact))});
            if (!row["valid"].toBool() || !row["room_coordinates"].toBool() || !row["resolved"].toBool()) return;
            auto lengths=row["bones"].toArray();
            if (lengths.size()!=7) return;
            for (int k=0;k<4;k++) {
                double m=lengths[k].toDouble();
                if (m>.1 && m<.8)
                    s.run("INSERT INTO shadow_lengths VALUES(?,?,?,?) ON CONFLICT(encounter,segment)"
                          " DO UPDATE SET metres=excluded.metres,capture=excluded.capture"
                          " WHERE excluded.capture>shadow_lengths.capture",{visit,k,m,stamp});
            }
        });
        q.erase(match);
    }
}

Rows Memory::shadowSamples(qint64 encounter)
{
    Rows reports;
    if (!store->db.tables().contains("shadow_fits")) return reports;
    for (const auto &r:store->query("SELECT report FROM shadow_fits WHERE encounter=? ORDER BY capture",{encounter}))
        reports.push_back(QJsonDocument::fromJson(r["report"].toString().toUtf8()).object());
    return reports;
}

QJsonArray Memory::shadowPriors(qint64 now)
{
    QJsonArray result;
    auto &s=*store;
    if (!s.shadowReady) return result;
    for (const auto &[key,visit]:s.active) {
        if (now-visit.last>s.gap || !s.latest.contains(key)) continue;
        // Only operator-linked identities may seed a later encounter. Never feed an
        // automatic suggestion back into the evidence used to score that identity.
        auto records=s.query(R"SQL(
            WITH history AS (
                SELECT b.segment,b.metres,row_number() OVER (
                    PARTITION BY e.session,e.node,e.tracker,b.segment ORDER BY b.capture DESC) AS rank
                FROM shadow_lengths b JOIN encounters e ON e.id=b.encounter
                JOIN encounters current ON current.id=? AND current.profile=e.profile
                WHERE e.last_ms<current.first_ms AND NOT
                    (e.session=current.session AND e.node=current.node AND e.tracker=current.tracker)
            )
            SELECT segment,avg(metres) AS mean,avg(metres*metres)-avg(metres)*avg(metres) AS variance
            FROM history WHERE rank=1 GROUP BY segment
        )SQL",{visit.id});
        QJsonArray bones{0,0,0,0,0,0,0};
        bool useful=false;
        for (auto r:records) {
            int k=r["segment"].toInt(-1);
            if (k>=0 && k<4 && r["variance"].toDouble()<=.0025) {
                bones[k]=r["mean"]; useful=true;
            }
        }
        if (useful) result.append(QJsonObject{{"node",key.first},{"tracker",key.second.toInt()},
            {"stamp",s.latest.at(key)},{"encounter",visit.id},{"bones",bones}});
    }
    return result;
}
}
