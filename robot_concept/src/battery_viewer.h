#pragma once
// "View data" on the `battery` node: a drawn battery whose fill is the state of charge (a bolt while
// charging), and the node's battery_* attributes as a table. Reads the graph on the main thread every
// second (the publish period); the node is written by this same agent, so a timer is simpler and
// surer than waiting for graph signals. An attribute the node does not carry shows "—", never a number.
// Non-Q_OBJECT: no MOC needed.

#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPainterPath>
#include <QTimer>
#include <QWidget>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <dsr/api/dsr_api.h>

namespace rc::viewers
{

// The battery drawing: body + terminal, fill proportional to soc, red → amber → green, bolt if charging.
class BatteryIcon : public QWidget
{
public:
	explicit BatteryIcon(QWidget* parent = nullptr) : QWidget(parent) { setMinimumSize(120, 220); }
	void set(std::optional<float> soc01, bool charging)
	{
		soc_ = soc01;
		charging_ = charging;
		update();
	}

protected:
	void paintEvent(QPaintEvent*) override
	{
		QPainter p(this);
		p.setRenderHint(QPainter::Antialiasing);
		const qreal W = width(), H = height();
		const qreal bw = std::min(W * 0.7, H * 0.42), bh = std::min(H * 0.85, bw * 2.0);
		const QRectF body((W - bw) / 2, (H - bh) / 2 + bh * 0.05, bw, bh * 0.95);
		const QRectF cap(body.center().x() - bw * 0.18, body.top() - bh * 0.05, bw * 0.36, bh * 0.05);

		p.setPen(Qt::NoPen);
		p.setBrush(QColor(70, 70, 70));
		p.drawRoundedRect(cap, 3, 3);
		p.setPen(QPen(QColor(70, 70, 70), 4));
		p.setBrush(QColor(245, 245, 245));
		p.drawRoundedRect(body, 10, 10);

		if (soc_.has_value())
		{
			const qreal s = std::clamp(*soc_, 0.f, 1.f);
			// red (0) → amber (0.5) → green (1), continuous
			const QColor c = s < 0.5 ? QColor::fromRgbF(0.85, 0.2 + 1.2 * s, 0.15)
			                         : QColor::fromRgbF(0.85 - 1.4 * (s - 0.5), 0.8, 0.15 + 0.2 * (s - 0.5));
			const QRectF inner = body.adjusted(8, 8, -8, -8);
			const QRectF fill(inner.left(), inner.bottom() - inner.height() * s, inner.width(), inner.height() * s);
			p.setPen(Qt::NoPen);
			p.setBrush(c);
			p.drawRoundedRect(fill, 5, 5);

			p.setPen(QColor(30, 30, 30));
			QFont f = p.font();
			f.setPointSizeF(std::max(10.0, bw * 0.2));
			f.setBold(true);
			p.setFont(f);
			p.drawText(body, Qt::AlignCenter, QString("%1 %").arg(100.0 * s, 0, 'f', 1));
		}
		else
		{
			p.setPen(QColor(120, 120, 120));
			p.drawText(body, Qt::AlignCenter, "no reading");
		}

		if (charging_)
		{
			const QPointF o(body.right() - bw * 0.05, body.top() + bh * 0.05);
			const qreal k = bw * 0.35;
			QPainterPath bolt;
			bolt.moveTo(o + QPointF(0.15 * k, 0));
			bolt.lineTo(o + QPointF(-0.35 * k, 0.6 * k));
			bolt.lineTo(o + QPointF(0.0, 0.6 * k));
			bolt.lineTo(o + QPointF(-0.2 * k, 1.2 * k));
			bolt.lineTo(o + QPointF(0.35 * k, 0.45 * k));
			bolt.lineTo(o + QPointF(0.0, 0.45 * k));
			bolt.closeSubpath();
			p.setPen(QPen(QColor(90, 70, 0), 1.5));
			p.setBrush(QColor(255, 205, 0));
			p.drawPath(bolt);
		}
	}

private:
	std::optional<float> soc_;
	bool charging_ = false;
};

class BatteryNodeViewer : public QWidget
{
public:
	BatteryNodeViewer(std::shared_ptr<DSR::DSRGraph> graph, std::uint64_t node_id, QString title,
	                  QWidget* parent = nullptr)
		: QWidget(parent), g_(std::move(graph)), id_(node_id)
	{
		setWindowTitle(std::move(title));
		setAttribute(Qt::WA_DeleteOnClose);
		auto* row = new QHBoxLayout(this);
		icon_ = new BatteryIcon(this);
		row->addWidget(icon_, 1);
		auto* form = new QFormLayout();
		const auto add = [&](const char* name) { auto* l = new QLabel("—", this); l->setTextInteractionFlags(Qt::TextSelectableByMouse); form->addRow(name, l); return l; };
		soc_l_    = add("State of charge");
		v_l_      = add("Voltage");
		a_l_      = add("Current");
		p_l_      = add("Drain power");
		ttg_l_    = add("Time to empty");
		chg_l_    = add("Charging");
		src_l_    = add("Source");
		row->addLayout(form, 1);
		resize(420, 260);

		auto* t = new QTimer(this);
		connect(t, &QTimer::timeout, this, [this]() { refresh(); });
		t->start(1000);
		refresh();
	}

private:
	void refresh()   // main thread
	{
		const auto n = g_->get_node(id_);
		if (not n.has_value())
			return;
		const auto f = [&](auto opt, int prec, const char* unit) -> QString
		{
			return opt.has_value() ? QString("%1 %2").arg(static_cast<double>(opt.value()), 0, 'f', prec).arg(unit) : QString("—");
		};
		const auto load = g_->get_attrib_by_name<battery_load_att>(n.value());
		const auto ttg  = g_->get_attrib_by_name<battery_TTG_att>(n.value());
		const auto chg  = g_->get_attrib_by_name<battery_charging_att>(n.value());
		const auto src  = g_->get_attrib_by_name<battery_source_att>(n.value());

		soc_l_->setText(f(load, 2, "%"));
		v_l_->setText(f(g_->get_attrib_by_name<battery_V_att>(n.value()), 2, "V"));
		a_l_->setText(f(g_->get_attrib_by_name<battery_A_att>(n.value()), 2, "A"));
		p_l_->setText(f(g_->get_attrib_by_name<battery_P_att>(n.value()), 1, "W"));
		if (ttg.has_value() and ttg.value() >= 0.f)
		{
			const int m = static_cast<int>(ttg.value() / 60.f);
			ttg_l_->setText(QString("%1 h %2 min").arg(m / 60).arg(m % 60, 2, 10, QChar('0')));
		}
		else
			ttg_l_->setText(ttg.has_value() ? "no drain" : "—");
		chg_l_->setText(chg.has_value() ? (chg.value() ? "yes" : "no") : "—");
		src_l_->setText(src.has_value() ? QString::fromStdString(static_cast<const std::string&>(src.value())) : "—");
		icon_->set(load.has_value() ? std::optional<float>(load.value() / 100.f) : std::nullopt,
		           chg.has_value() and chg.value());
	}

	std::shared_ptr<DSR::DSRGraph> g_;
	std::uint64_t id_;
	BatteryIcon* icon_ = nullptr;
	QLabel *soc_l_, *v_l_, *a_l_, *p_l_, *ttg_l_, *chg_l_, *src_l_;
};

}  // namespace rc::viewers
