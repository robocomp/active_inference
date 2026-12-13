#include "repertory_io.h"
#include "../../common/thumbs/thumb_select.h"

#include <array>
#include <QByteArray>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>

#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <locale>
#include <optional>
#include <print>
#include <system_error>

namespace fs = std::filesystem;

namespace ltom
{
namespace
{
bool end_from(const QString& s, End& out)
{
    for (End e : {End::alive, End::death, End::owner_exit, End::gap})
        if (s == end_name(e)) { out = e; return true; }
    return false;
}

QJsonObject kf_json(const Keyframe& k)
{
    QJsonObject j;
    j["t_ms"] = static_cast<double>(k.t_ms);
    j["room_key"] = static_cast<double>(k.room_key);
    j["x"] = k.pose.x; j["y"] = k.pose.y; j["yaw"] = k.pose.yaw;
    j["vx"] = k.pose.vx; j["vy"] = k.pose.vy; j["vyaw"] = k.pose.vyaw;
    return j;
}
Keyframe kf_from(const QJsonObject& j)
{
    Keyframe k;
    k.t_ms = static_cast<std::int64_t>(j["t_ms"].toDouble());
    k.room_key = static_cast<std::int64_t>(j["room_key"].toDouble(-1));
    k.pose = Pose2{j["x"].toDouble(), j["y"].toDouble(), j["yaw"].toDouble(),
                   j["vx"].toDouble(), j["vy"].toDouble(), j["vyaw"].toDouble()};
    return k;
}
bool parse_uid(const QString& s, std::uint64_t& out);

QJsonObject to_json(const Entry& e)
{
    QJsonObject o;
    o["uid"] = QString::number(e.uid);                 // decimal string: a double loses uint64 precision
    o["cls"] = QString::fromStdString(e.cls);
    o["name"] = QString::fromStdString(e.name);
    o["w"] = static_cast<double>(e.w);
    o["d"] = static_cast<double>(e.d);
    o["h"] = static_cast<double>(e.h);
    if (not e.color_name.empty())
    {
        o["color_name"] = QString::fromStdString(e.color_name);
        o["color_prob"] = static_cast<double>(e.color_prob);
    }
    if (e.exist_prob.has_value()) o["exist_prob"] = static_cast<double>(*e.exist_prob);   // absent = never stated
    if (e.exist_n > 0)   // the pool behind exist_prob (RO3); absent in older files
    {
        o["exist_sum"] = e.exist_sum;
        o["exist_n"] = static_cast<double>(e.exist_n);
    }
    o["n_sightings"] = static_cast<double>(e.n_sightings);
    QJsonArray lives;
    for (const Life& l : e.lives)
    {
        QJsonObject j;
        j["born_ms"] = static_cast<double>(l.born_ms);
        j["first_seen_ms"] = static_cast<double>(l.first_seen_ms);
        j["last_seen_ms"] = static_cast<double>(l.last_seen_ms);
        j["end_ms"] = static_cast<double>(l.end_ms);
        j["end"] = end_name(l.end);
        lives.append(j);
    }
    o["lives"] = lives;
    QJsonArray kfs;
    for (const Keyframe& k : e.keyframes) kfs.append(kf_json(k));
    o["keyframes"] = kfs;
    // The identity link (2026-11-15): absent fields = none, so an older file loads unchanged.
    if (e.continued_by.has_value()) o["continued_by"] = QString::number(*e.continued_by);
    if (e.continues.has_value()) o["continues"] = QString::number(*e.continues);
    if (not e.moves.empty())
    {
        QJsonArray mv;
        for (const Move& m : e.moves)
        {
            QJsonObject j;
            j["t_ms"] = static_cast<double>(m.t_ms);
            j["live_uid"] = QString::number(m.live_uid);
            j["from"] = kf_json(m.from);
            j["to"] = kf_json(m.to);
            j["confirmed"] = m.confirmed;
            j["prob"] = static_cast<double>(m.prob);
            if (m.seen_prob.has_value()) j["seen_prob"] = static_cast<double>(*m.seen_prob);
            if (m.question_stamp != 0) j["question_stamp"] = QString::number(m.question_stamp);
            if (m.asked) j["asked"] = true;
            mv.append(j);
        }
        o["moves"] = mv;
    }
    if (not e.gone.empty())
    {
        QJsonArray gn;
        for (const GoneFromRoom& g : e.gone)
        {
            QJsonObject j;
            j["t_ms"] = static_cast<double>(g.t_ms);
            j["room_key"] = static_cast<double>(g.room_key);
            j["words"] = QString::fromStdString(g.words);
            gn.append(j);
        }
        o["gone"] = gn;
    }
    if (e.said_new) o["said_new"] = true;
    if (not e.yaw_convention.empty()) o["yaw_convention"] = QString::fromStdString(e.yaw_convention);   // absent = unstated
    QJsonArray thumbs;
    for (const auto& [bin, t] : e.thumbs)
    {
        QJsonObject j;
        j["bin"] = bin;
        j["of_bins"] = rc::thumbs::kViewBins;
        j["score"] = static_cast<double>(t.score);
        j["jpeg"] = QString::fromLatin1(QByteArray(reinterpret_cast<const char*>(t.jpeg.data()), static_cast<qsizetype>(t.jpeg.size())).toBase64());
        thumbs.append(j);
    }
    o["thumbs"] = thumbs;
    return o;
}

bool parse_uid(const QString& s, std::uint64_t& out)
{
    const std::string b = s.toStdString();
    const char* first = b.data();
    const char* last = first + b.size();
    const auto [p, ec] = std::from_chars(first, last, out);
    return ec == std::errc{} and p == last and first != last;
}

QJsonObject said_json(const Said& s)
{
    QJsonObject j;
    j["t_ms"] = static_cast<double>(s.t_ms);           // epoch ms < 2^53: exact in a double
    j["words"] = QString::fromStdString(s.words);
    return j;
}
Said said_from(const QJsonObject& j)
{
    return Said{static_cast<std::int64_t>(j["t_ms"].toDouble()), j["words"].toString().toStdString()};
}
QJsonObject to_json(const Human& h)
{
    QJsonObject o;
    o["id"] = QString::fromStdString(h.id);
    o["role"] = QString::fromStdString(h.role);
    QJsonArray names;
    for (const NameRecord& n : h.names)
    {
        QJsonObject j = said_json(n.said);
        j["value"] = QString::fromStdString(n.value);
        names.append(j);
    }
    o["names"] = names;
    QJsonArray things;
    for (const Ownership& t : h.things)
    {
        QJsonObject j = said_json(t.said);
        j["object_uid"] = QString::number(t.object_uid);
        j["cls"] = QString::fromStdString(t.cls);
        j["name_when_said"] = QString::fromStdString(t.name_when_said);
        if (t.retracted) j["retracted"] = said_json(*t.retracted);
        things.append(j);
    }
    o["things"] = things;
    QJsonArray beliefs;
    for (const Belief& b : h.beliefs)
    {
        QJsonObject j;
        j["key"] = QString::fromStdString(b.key);
        QJsonArray recs;
        for (const BeliefRecord& r : b.records)
        {
            QJsonObject x = said_json(r.said);
            x["yes"] = r.yes;
            x["object_uid"] = QString::number(r.object_uid);
            recs.append(x);
        }
        j["records"] = recs;
        QJsonArray fg;
        for (const Said& f : b.forgotten) fg.append(said_json(f));
        j["forgotten"] = fg;
        beliefs.append(j);
    }
    if (not h.beliefs.empty()) o["beliefs"] = beliefs;
    QJsonArray given;
    for (const GivenName& g : h.given)
    {
        QJsonObject j = said_json(g.said);
        j["target"] = g.target == Target::object ? "object" : "room";
        j["id"] = QString::number(g.id);
        j["value"] = QString::fromStdString(g.value);
        given.append(j);
    }
    if (not h.given.empty()) o["given"] = given;
    QJsonArray prefs;   // scope `now` lives only while the chat is there: never written
    for (const PrefRecord& r : h.preferences)
    {
        if (r.pref.scope == rc::pref::Scope::now) continue;
        QJsonObject j = said_json(r.said);
        j["value"] = QString::fromStdString(rc::pref::encode_claim(r.pref));
        if (r.retracted) j["retracted"] = said_json(*r.retracted);
        prefs.append(j);
    }
    if (not prefs.isEmpty()) o["preferences"] = prefs;
    QJsonArray reports;
    for (const ReportRecord& r : h.reports)
    {
        QJsonObject j = said_json(r.said);
        j["value"] = QString::fromStdString(rc::reported::encode_claim(r.report));
        j["stamp"] = QString::number(r.stamp);
        if (r.outcome) j["outcome"] = static_cast<double>(*r.outcome);
        if (r.superseded_by != 0) j["superseded_by"] = QString::number(r.superseded_by);
        reports.append(j);
    }
    if (not reports.isEmpty()) o["reports"] = reports;
    return o;
}

bool from_json(const QJsonObject& o, Human& h)
{
    h.id = o["id"].toString("human_1").toStdString();
    h.role = o["role"].toString("developer").toStdString();
    for (const QJsonValue& v : o["names"].toArray())
    {
        const QJsonObject j = v.toObject();
        h.names.push_back(NameRecord{j["value"].toString().toStdString(), said_from(j)});
    }
    for (const QJsonValue& v : o["things"].toArray())
    {
        const QJsonObject j = v.toObject();
        Ownership t;
        if (not parse_uid(j["object_uid"].toString(), t.object_uid)) return false;
        t.cls = j["cls"].toString().toStdString();
        t.name_when_said = j["name_when_said"].toString().toStdString();
        t.said = said_from(j);
        if (j.contains("retracted")) t.retracted = said_from(j["retracted"].toObject());
        h.things.push_back(std::move(t));
    }
    for (const QJsonValue& v : o["beliefs"].toArray())   // absent (older file) = nothing learned yet
    {
        const QJsonObject j = v.toObject();
        Belief b;
        b.key = j["key"].toString().toStdString();
        for (const QJsonValue& rv : j["records"].toArray())
        {
            const QJsonObject x = rv.toObject();
            BeliefRecord r;
            r.said = said_from(x);
            r.yes = x["yes"].toBool();
            if (not parse_uid(x["object_uid"].toString(), r.object_uid)) return false;
            b.records.push_back(std::move(r));
        }
        for (const QJsonValue& fv : j["forgotten"].toArray()) b.forgotten.push_back(said_from(fv.toObject()));
        h.beliefs.push_back(std::move(b));
    }
    for (const QJsonValue& v : o["given"].toArray())   // absent (older file) = nothing named yet
    {
        const QJsonObject j = v.toObject();
        GivenName g;
        const QString t = j["target"].toString();
        if (t != "object" and t != "room") return false;
        g.target = t == "object" ? Target::object : Target::room;
        if (not parse_uid(j["id"].toString(), g.id)) return false;
        g.value = j["value"].toString().toStdString();
        g.said = said_from(j);
        h.given.push_back(std::move(g));
    }
    for (const QJsonValue& v : o["preferences"].toArray())   // absent (older file) = none stated
    {
        const QJsonObject j = v.toObject();
        auto p = rc::pref::decode_claim(j["value"].toString().toStdString());
        if (not p.has_value()) return false;
        PrefRecord r{*p, said_from(j), std::nullopt};
        r.pref.words = r.said.words;
        r.pref.said_ms = r.said.t_ms;
        if (j.contains("retracted")) r.retracted = said_from(j["retracted"].toObject());
        h.preferences.push_back(std::move(r));
    }
    for (const QJsonValue& v : o["reports"].toArray())   // absent (older file) = nothing reported yet
    {
        const QJsonObject j = v.toObject();
        auto rep = rc::reported::decode_claim(j["value"].toString().toStdString());
        if (not rep.has_value()) continue;   // a predicate this build does not know (a newer file): skip it, keep loading
        ReportRecord r{*rep, said_from(j), std::nullopt, 0};
        if (not parse_uid(j["stamp"].toString(), r.stamp)) return false;
        if (j.contains("outcome")) r.outcome = static_cast<float>(j["outcome"].toDouble());
        if (j.contains("superseded_by") and not parse_uid(j["superseded_by"].toString(), r.superseded_by)) return false;
        h.reports.push_back(std::move(r));
    }
    return true;
}

bool from_json(const QJsonObject& o, Entry& e)
{
    if (not parse_uid(o["uid"].toString(), e.uid)) return false;
    e.cls = o["cls"].toString().toStdString();
    e.name = o["name"].toString().toStdString();
    e.w = static_cast<float>(o["w"].toDouble());
    e.d = static_cast<float>(o["d"].toDouble());
    e.h = static_cast<float>(o["h"].toDouble());
    e.color_name = o["color_name"].toString().toStdString();   // absent (older file) = never measured
    e.color_prob = static_cast<float>(o["color_prob"].toDouble());
    if (o.contains("exist_prob")) e.exist_prob = static_cast<float>(o["exist_prob"].toDouble());   // older file: never stated
    if (o.contains("exist_n"))   // older file: no pool, its exist_prob counts as one statement (Repertory::observe)
    {
        e.exist_sum = o["exist_sum"].toDouble();
        e.exist_n = static_cast<std::int64_t>(o["exist_n"].toDouble());
    }
    e.n_sightings = static_cast<std::int64_t>(o["n_sightings"].toDouble());
    for (const QJsonValue& v : o["lives"].toArray())
    {
        const QJsonObject j = v.toObject();
        Life l;
        l.born_ms = static_cast<std::int64_t>(j["born_ms"].toDouble());
        l.first_seen_ms = static_cast<std::int64_t>(j["first_seen_ms"].toDouble());
        l.last_seen_ms = static_cast<std::int64_t>(j["last_seen_ms"].toDouble());
        l.end_ms = static_cast<std::int64_t>(j["end_ms"].toDouble(-1));
        if (not end_from(j["end"].toString(), l.end)) return false;
        e.lives.push_back(l);
    }
    for (const QJsonValue& v : o["keyframes"].toArray()) e.keyframes.push_back(kf_from(v.toObject()));
    if (o.contains("continued_by"))
    {
        std::uint64_t u = 0;
        if (not parse_uid(o["continued_by"].toString(), u)) return false;
        e.continued_by = u;
    }
    if (o.contains("continues"))
    {
        std::uint64_t u = 0;
        if (not parse_uid(o["continues"].toString(), u)) return false;
        e.continues = u;
    }
    for (const QJsonValue& v : o["moves"].toArray())
    {
        const QJsonObject j = v.toObject();
        Move m;
        m.t_ms = static_cast<std::int64_t>(j["t_ms"].toDouble());
        if (not parse_uid(j["live_uid"].toString(), m.live_uid)) return false;
        m.from = kf_from(j["from"].toObject());
        m.to = kf_from(j["to"].toObject());
        m.confirmed = j["confirmed"].toBool();
        m.prob = static_cast<float>(j["prob"].toDouble());
        if (j.contains("seen_prob")) m.seen_prob = static_cast<float>(j["seen_prob"].toDouble());   // older file: never stated
        if (j.contains("question_stamp") and not parse_uid(j["question_stamp"].toString(), m.question_stamp)) return false;
        m.asked = j["asked"].toBool();
        e.moves.push_back(m);
    }
    for (const QJsonValue& v : o["gone"].toArray())
    {
        const QJsonObject j = v.toObject();
        e.gone.push_back(GoneFromRoom{static_cast<std::int64_t>(j["t_ms"].toDouble()),
                                      static_cast<std::int64_t>(j["room_key"].toDouble(-1)), j["words"].toString().toStdString()});
    }
    e.said_new = o["said_new"].toBool();   // absent = false (files written before 2026-11-16)
    e.yaw_convention = o["yaw_convention"].toString().toStdString();   // absent = "" (unstated; files written before K2b)
    for (const QJsonValue& v : o["thumbs"].toArray())   // absent in files written before thumbnails existed
    {
        const QJsonObject j = v.toObject();
        if (j["of_bins"].toInt() != rc::thumbs::kViewBins) continue;   // its bin number would point the wrong way; a better view replaces it
        const QByteArray raw = QByteArray::fromBase64(j["jpeg"].toString().toLatin1());
        e.thumbs[j["bin"].toInt()] = {static_cast<float>(j["score"].toDouble()), std::vector<std::uint8_t>(raw.begin(), raw.end())};
    }
    return true;
}

// Parses one file into a scratch list; nothing is inserted unless the whole file is good.
bool try_parse(const fs::path& file, std::vector<Entry>& out, std::optional<Human>& human)
{
    std::ifstream f(file, std::ios::binary);
    if (not f) return false;
    const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    QJsonParseError err;
    const QJsonDocument doc = QJsonDocument::fromJson(QByteArray(text.data(), static_cast<qsizetype>(text.size())), &err);
    if (err.error != QJsonParseError::NoError or not doc.isObject()) return false;
    const QJsonObject root = doc.object();
    if (root["version"].toInt(-1) != 1 or not root["entries"].isArray()) return false;
    for (const QJsonValue& v : root["entries"].toArray())
    {
        Entry e;
        if (not from_json(v.toObject(), e)) return false;
        out.push_back(std::move(e));
    }
    // ONE human today; the list is there so more can come later. Absent (older file) = no human known yet.
    const QJsonArray humans = root["humans"].toArray();
    if (not humans.isEmpty())
    {
        Human h;
        if (not from_json(humans.first().toObject(), h)) return false;
        human = std::move(h);
    }
    return true;
}

std::string fmt_double(double v)
{
    char buf[40];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
}
}

LoadResult load_repertory(const fs::path& file, Repertory& into) { return load_repertory(file, into, nullptr); }

LoadResult load_repertory(const fs::path& file, Repertory& into, HumanBook* human_out)
{
    std::error_code ec;
    fs::path prev = file; prev += ".prev";
    const bool have_main = fs::exists(file, ec);
    const bool have_prev = fs::exists(prev, ec);
    if (not have_main and not have_prev) return LoadResult::missing;

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    // A bad file is never left where the next save would rotate it over a good copy.
    bool blocked = false;
    auto move_aside = [&](const fs::path& p)
    {
        fs::path bad = p; bad += ".bad." + std::to_string(ms);
        fs::rename(p, bad, ec);
        if (ec)
        {
            blocked = true;
            std::println(stderr, "⚠⚠ ltom: CANNOT move bad {} aside ({}): saving is disabled so it cannot clobber the good copy",
                         p.string(), ec.message());
        }
        return bad;
    };

    std::vector<Entry> got;
    std::optional<Human> human;
    auto take_human = [&] { if (human_out and human) human_out->set(std::move(*human)); };
    if (have_main and try_parse(file, got, human))
    {
        for (Entry& e : got) into.insert_loaded(std::move(e));
        take_human();
        return LoadResult::loaded;
    }
    got.clear();
    human.reset();
    if (have_prev and try_parse(prev, got, human))
    {
        std::println(stderr, "⚠ ltom: {} unreadable or missing, falling back to {}", file.string(), prev.string());
        if (have_main)
        {
            const auto bad = move_aside(file);
            if (not blocked) std::println(stderr, "⚠ ltom: bad main moved aside to {}", bad.string());
        }
        for (Entry& e : got) into.insert_loaded(std::move(e));
        take_human();
        return blocked ? LoadResult::blocked : LoadResult::loaded_prev;
    }
    for (const fs::path* p : std::array<const fs::path*, 2>{&file, &prev})
        if (fs::exists(*p, ec))
        {
            const auto bad = move_aside(*p);
            if (not blocked) std::println(stderr, "⚠⚠ ltom: unreadable {} moved aside to {}", p->string(), bad.string());
        }
    std::println(stderr, "⚠⚠ ltom: starting EMPTY");
    return blocked ? LoadResult::blocked : LoadResult::unreadable;
}

bool save_repertory(const fs::path& file, const Repertory& r) { return save_repertory(file, r, nullptr); }

bool save_repertory(const fs::path& file, const Repertory& r, const HumanBook* human)
{
    QJsonArray entries;
    for (const auto& [uid, e] : r.entries()) entries.append(to_json(e));
    QJsonObject root;
    root["version"] = 1;
    root["entries"] = entries;
    if (human) root["humans"] = QJsonArray{to_json(human->human())};
    const QByteArray bytes = QJsonDocument(root).toJson(QJsonDocument::Indented);

    fs::path tmp = file; tmp += ".tmp";
    fs::path prev = file; prev += ".prev";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.imbue(std::locale::classic());
        f.write(bytes.constData(), bytes.size());
        f.flush();
        if (not f) { std::println(stderr, "⚠ ltom: cannot write {}", tmp.string()); return false; }
    }
    std::error_code ec;
    if (fs::exists(file, ec))
    {
        fs::rename(file, prev, ec);
        if (ec) { std::println(stderr, "⚠ ltom: cannot rotate {} to .prev: {}", file.string(), ec.message()); return false; }
    }
    fs::rename(tmp, file, ec);
    if (ec) { std::println(stderr, "⚠ ltom: cannot rename {} into place: {}", tmp.string(), ec.message()); return false; }
    return true;
}

bool write_csv(const fs::path& file, const Repertory& r)
{
    std::ofstream f(file, std::ios::trunc);
    f.imbue(std::locale::classic());
    f << "uid,owner,class,name,lives,state,born_ms,first_seen_ms,last_seen_ms,end_ms,room_key,x,y,yaw,sx,sy,w,d,h,n_sightings,n_keyframes\n";
    for (const auto& [uid, e] : r.entries())
    {
        Life l; Keyframe k;
        if (not e.lives.empty()) l = e.lives.back();
        if (not e.keyframes.empty()) k = e.keyframes.back();
        f << uid << ',' << owner_of(uid) << ',' << e.cls << ',' << e.name << ',' << e.lives.size() << ','
          << end_name(l.end) << ',' << l.born_ms << ',' << l.first_seen_ms << ',' << l.last_seen_ms << ',' << l.end_ms << ','
          << k.room_key << ',' << fmt_double(k.pose.x) << ',' << fmt_double(k.pose.y) << ',' << fmt_double(k.pose.yaw) << ','
          << fmt_double(std::sqrt(k.pose.vx)) << ',' << fmt_double(std::sqrt(k.pose.vy)) << ','
          << fmt_double(e.w) << ',' << fmt_double(e.d) << ',' << fmt_double(e.h) << ','
          << e.n_sightings << ',' << e.keyframes.size() << '\n';
    }
    f.flush();
    return static_cast<bool>(f);
}
}
