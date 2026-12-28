#include "posture_rules.h"
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <cstdio>
#include <map>

using namespace rc::human;

int main(int argc,char **argv)
{
    if (argc!=4) {
        fprintf(stderr,"Usage: posture_validate RULES.json TARGET INPUT.jsonl\n");
        return 2;
    }
    PostureRules rules;
    QString error, target=QString::fromUtf8(argv[2]);
    QFile definitions(argv[1]), input(argv[3]);
    if (!definitions.open(QIODevice::ReadOnly) || definitions.size()>65536 ||
        !rules.load(definitions.readAll(),error) || !rules.contains(target)) {
        fprintf(stderr,"Invalid repertoire or unknown target %s %s\n",argv[2],qPrintable(error));
        return 2;
    }
    if (!input.open(QIODevice::ReadOnly)) {
        fprintf(stderr,"%s\n",qPrintable(input.errorString()));
        return 2;
    }
    using Key=std::pair<QString,int>;
    std::map<Key,PostureRules::State> states;
    std::map<Key,double> times;
    int line=0;
    while (!input.atEnd()) {
        auto row=QJsonDocument::fromJson(input.readLine()).object();
        ++line;
        auto invalid=[&] {
            fprintf(stderr,"Invalid or out-of-order input on line %d\n",line);
            return 2;
        };
        Key key{row["node"].toString(),row["tracker"].toInt(-1)};
        auto stamp=row["stamp"].toInteger(-1);
        bool legacy=!row.contains("schema");
        double t=legacy ? stamp*.001 : row["seconds"].toDouble(-1);
        float threshold=legacy ? 0.f : row["threshold"].toDouble(-1);
        if (key.first.isEmpty() || key.second<0 || stamp<0 || !row["room_coordinates"].isBool() ||
            (!legacy && row["schema"].toInt()!=1) || threshold<0 || threshold>100 ||
            t<0 || (times.contains(key) && t<=times.at(key))) return invalid();
        times[key]=t;
        KpArray p;
        auto coords=row["pose"].toArray();
        PostureRules::Confidence conf;
        if (row.contains("confidence")) {
            auto values=row["confidence"].toArray();
            if (values.size()!=NUM_KP) return invalid();
            conf.emplace();
            for (int k=0;k<NUM_KP;++k) {
                if (!values[k].isDouble() && !values[k].isNull()) return invalid();
                (*conf)[k]=values[k].toDouble(NAN);
            }
        }
        QJsonObject report;
        if (row["room_coordinates"].toBool() && !(legacy && row["valid"]==false)) {
            if (coords.size()!=3*NUM_KP) return invalid();
            for (int i=0;i<coords.size();++i) {
                if (!coords[i].isDouble() && !coords[i].isNull()) return invalid();
                p(i/3,i%3)=coords[i].toDouble(NAN);
            }
            report=rules.update(states[key],t,p,conf,threshold,target);
            if (row["fit_rejected"].toBool()) {
                report["status"]="undetermined";
                report["reason"]="held_fit";
            }
        } else {
            states.erase(key);
            report={{"target",target},{"status","undetermined"},{"reason","no_room_fit"}};
        }
        for (auto k:{"node","tracker","frame","stamp","current","dropped","joint_std_mm","fit_rejected"})
            if (row.contains(k)) report[k]=row[k];
        report["legacy"]=legacy;
        report["seconds"]=t;
        if (puts(QJsonDocument(report).toJson(QJsonDocument::Compact))<0) return 1;
    }
    if (!line) { fprintf(stderr,"Empty recording\n"); return 2; }
    return 0;
}
