#include "memory.h"
#include <QCoreApplication>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <toml++/toml.h>
#include <iostream>

static void replay(lthm::Memory& memory, const QString& path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) throw std::runtime_error(file.errorString().toStdString());
    while (!file.atEnd())
    {
        const auto frame = QJsonDocument::fromJson(file.readLine()).object();
        const auto ms = frame["ms"].toInteger(-1);
        if (ms < 0 || !frame["people"].isArray()) throw std::invalid_argument("Invalid frame");
        std::vector<lthm::Observation> people;
        for (auto item : frame["people"].toArray())
        {
            const auto row = item.toArray();
            if ((row.size()!=3 && (row.size()!=4 || !row[3].isObject())) || !(row[2].isNull() || row[2].isString()))
                throw std::invalid_argument("Expected [node,tracker,room]");
            auto key = [&](int i) {
                if (row[i].isString()) return row[i].toString();
                if (row[i].isDouble()) return QString::number(row[i].toInteger());
                throw std::invalid_argument("Invalid track key");
            };
            people.push_back({key(0),key(1),row[2].toString(),row.at(3).toObject()});
        }
        lthm::print_rows(memory.observe(ms,people));
    }
}

int main(int argc, char** argv)
try
{
    QCoreApplication app(argc,argv);
    auto args = app.arguments().mid(1);
    const auto op = args.value(0);
    const auto path = qEnvironmentVariable("LTHM_DB");
    if (op == "replay" && path.isEmpty()) throw std::invalid_argument("Replay requires --db");
    auto config = toml::parse_file(qEnvironmentVariable("LTHM_CONFIG","etc/config.toml").toStdString());
    lthm::Memory memory(path,config["Memory"]["gap_ms"].value<int>().value(),
                        config["Memory"]["group_ms"].value<int>().value());
    if (op=="replay" && args.size()==2) replay(memory,args[1]);
    else if (op=="shadow" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows(memory.shadowSamples(args[1].toLongLong()));
    else if ((op=="trajectory" || op=="observations") && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows(memory.samples(args[1].toLongLong(), op=="trajectory"));
    else if (op=="bones" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows(memory.bones(args[1].toLongLong()));
    else if (op=="atlas" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows(memory.atlas(args[1].toLongLong()));
    else if (op=="identify-dino" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows({memory.identify(args[1].toLongLong(),true,false)});
    else if (op=="identify-bones" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows({memory.identify(args[1].toLongLong(),false)});
    else if (op=="identify" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows({memory.identify(args[1].toLongLong())});
    else if (op=="history" && args.size()==2 && args[1].toLongLong()>0)
        lthm::print_rows(memory.history(args[1].toLongLong()));
    else if (args.size()==1) lthm::print_rows(memory.list(op));
    else lthm::print_rows({memory.edit(args)});
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return 1;
}
