"""Initialize backend tables and seed sample order/return data for local testing.

Run from the repository root:
    venv\\Scripts\\python.exe -B -m scripts.seed_order_data
"""

from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from dotenv import load_dotenv
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.db.session import create_engine_from_url, create_session_factory, init_db
from backend.models import (
    Address,
    Order,
    OrderItem,
    Payment,
    Product,
    Refund,
    ReturnDecisionProposal,
    ReturnItem,
    ReturnRequest,
    ReturnStatusHistory,
    Shipment,
    User,
    UserProfile,
)
from backend.models.enums import (
    DecisionSource,
    OrderStatus,
    PaymentMethod,
    PaymentStatus,
    ProductStatus,
    RefundStatus,
    ReturnItemCondition,
    ReturnMethod,
    ReturnReason,
    ReturnStatus,
    ShipmentDirection,
    ShipmentStatus,
    StatusChangeSource,
    UserRole,
    UserStatus,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ORDER_READ_TABLES = (
    "orders",
    "order_items",
    "payments",
    "shipments",
    "return_requests",
    "return_items",
    "return_status_history",
    "refunds",
)

CUSTOMER_1_ID = UUID("11111111-1111-4111-8111-111111111111")
CUSTOMER_2_ID = UUID("22222222-2222-4222-8222-222222222222")
ADMIN_USER_ID = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")


def _seed_id(name: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"automous-return-seed:{name}")


def _ensure_user(
    session: Session,
    *,
    user_id: UUID,
    email: str,
    phone: str,
    full_name: str,
    role: UserRole,
) -> User:
    existing = session.get(User, user_id) or session.scalar(select(User).where(User.email == email))
    if existing is not None:
        return existing
    now = datetime.now(UTC)
    user = User(
        id=user_id,
        email=email,
        phone=phone,
        password_hash="seed-placeholder-not-for-login",
        role=role,
        status=UserStatus.ACTIVE,
        email_verified_at=now,
    )
    user.profile = UserProfile(
        user_id=user_id,
        full_name=full_name,
        preferred_language="vi",
    )
    session.add(user)
    session.flush()
    return user


def _ensure_address(
    session: Session,
    *,
    key: str,
    user_id: UUID,
    recipient_name: str,
    phone: str,
    province: str,
    district: str,
    ward: str,
    address_line: str,
) -> Address:
    address_id = _seed_id(f"address:{key}")
    existing = session.get(Address, address_id)
    if existing is not None:
        return existing
    address = Address(
        id=address_id,
        user_id=user_id,
        recipient_name=recipient_name,
        phone=phone,
        country="Vietnam",
        province=province,
        district=district,
        ward=ward,
        address_line=address_line,
        postal_code="700000",
        is_default=True,
    )
    session.add(address)
    return address


def _ensure_product(session: Session, *, sku: str, name: str, description: str) -> Product:
    existing = session.scalar(select(Product).where(Product.sku == sku))
    if existing is not None:
        return existing
    product = Product(
        id=_seed_id(f"product:{sku}"),
        sku=sku,
        name=name,
        description=description,
        status=ProductStatus.ACTIVE,
    )
    session.add(product)
    session.flush()
    return product


def _ensure_order(
    session: Session,
    *,
    order_number: str,
    user_id: UUID,
    status: OrderStatus,
    subtotal: Decimal,
    discount_amount: Decimal,
    shipping_fee: Decimal,
    total_amount: Decimal,
    placed_at: datetime,
    delivered_at: datetime | None,
    shipping_snapshot: dict,
    items_spec: list[tuple[Product, int, Decimal]],
    payment_spec: tuple[str, PaymentMethod, PaymentStatus, Decimal, datetime | None],
    shipment_spec: tuple[str, str, ShipmentStatus, datetime | None, datetime | None] | None,
) -> tuple[Order, list[OrderItem], Payment]:
    existing = session.scalar(select(Order).where(Order.order_number == order_number))
    if existing is not None:
        order_items = list(session.scalars(select(OrderItem).where(OrderItem.order_id == existing.id)))
        payment = session.scalar(select(Payment).where(Payment.order_id == existing.id))
        assert payment is not None
        return existing, order_items, payment

    order = Order(
        id=_seed_id(f"order:{order_number}"),
        order_number=order_number,
        user_id=user_id,
        source="internal",
        external_order_id=f"EXT-{order_number}",
        status=status,
        currency="VND",
        subtotal=subtotal,
        discount_amount=discount_amount,
        shipping_fee=shipping_fee,
        total_amount=total_amount,
        shipping_address_snapshot=shipping_snapshot,
        placed_at=placed_at,
        delivered_at=delivered_at,
    )
    session.add(order)
    session.flush()

    order_items: list[OrderItem] = []
    for product, qty, unit_price in items_spec:
        item = OrderItem(
            id=_seed_id(f"order-item:{order_number}:{product.sku}"),
            order_id=order.id,
            product_id=product.id,
            product_name_snapshot=product.name,
            sku_snapshot=product.sku,
            quantity=qty,
            unit_price=unit_price,
            line_total=unit_price * qty,
        )
        session.add(item)
        order_items.append(item)

    provider, method, pay_status, pay_amount, paid_at = payment_spec
    payment = Payment(
        id=_seed_id(f"payment:{order_number}"),
        order_id=order.id,
        provider=provider,
        method=method,
        provider_transaction_id=f"TXN-{order_number}",
        amount=pay_amount,
        currency="VND",
        status=pay_status,
        paid_at=paid_at,
    )
    session.add(payment)

    if shipment_spec is not None:
        carrier, tracking, ship_status, shipped_at, ship_delivered_at = shipment_spec
        session.add(
            Shipment(
                id=_seed_id(f"shipment:outbound:{order_number}"),
                order_id=order.id,
                return_request_id=None,
                direction=ShipmentDirection.OUTBOUND,
                provider=carrier,
                tracking_number=tracking,
                tracking_url=f"https://tracking.example/{tracking}",
                status=ship_status,
                shipped_at=shipped_at,
                delivered_at=ship_delivered_at,
            )
        )

    session.flush()
    return order, order_items, payment


def _grant_order_reader_select(session: Session, reader_username: str) -> None:
    if session.get_bind().dialect.name != "postgresql":
        return
    quoted_user = f'"{reader_username}"'
    for table_name in _ORDER_READ_TABLES:
        session.execute(text(f"GRANT SELECT ON TABLE {table_name} TO {quoted_user}"))


def seed_sample_data(session: Session) -> dict[str, object]:
    """Insert deterministic sample data for order lookup and return workflows."""
    now = datetime.now(UTC).replace(microsecond=0)

    customer_1 = _ensure_user(
        session,
        user_id=CUSTOMER_1_ID,
        email="minhanh.nguyen@example.com",
        phone="+84901000001",
        full_name="Nguyen Minh Anh",
        role=UserRole.CUSTOMER,
    )
    customer_2 = _ensure_user(
        session,
        user_id=CUSTOMER_2_ID,
        email="quocbao.tran@example.com",
        phone="+84901000002",
        full_name="Tran Quoc Bao",
        role=UserRole.CUSTOMER,
    )
    admin_user = _ensure_user(
        session,
        user_id=ADMIN_USER_ID,
        email="admin.returns@example.com",
        phone="+84901000099",
        full_name="Return Operations Admin",
        role=UserRole.ADMIN,
    )

    _ensure_address(
        session,
        key="customer1",
        user_id=customer_1.id,
        recipient_name="Nguyen Minh Anh",
        phone="+84901000001",
        province="TP. Ho Chi Minh",
        district="Quan 1",
        ward="Phuong Ben Nghe",
        address_line="12 Le Loi",
    )
    _ensure_address(
        session,
        key="customer2",
        user_id=customer_2.id,
        recipient_name="Tran Quoc Bao",
        phone="+84901000002",
        province="Ha Noi",
        district="Cau Giay",
        ward="Dich Vong",
        address_line="88 Xuan Thuy",
    )

    products = {
        "sony": _ensure_product(
            session,
            sku="SKU-SONY-XM5",
            name="Tai nghe Bluetooth Sony WH-1000XM5",
            description="Tai nghe chup tai chong on chu dong",
        ),
        "anker": _ensure_product(
            session,
            sku="SKU-ANKER-100W",
            name="Cap sac USB-C Anker 100W",
            description="Cap sac nhanh dai 1.8m",
        ),
        "uniqlo": _ensure_product(
            session,
            sku="SKU-UNI-JKT-M",
            name="Ao khoac gio chong nuoc Uniqlo",
            description="Ao khoac gio mau xam size M",
        ),
        "keychron": _ensure_product(
            session,
            sku="SKU-KEY-K2PRO",
            name="Ban phim co Keychron K2 Pro",
            description="Ban phim co khong day layout 75%",
        ),
        "logitech": _ensure_product(
            session,
            sku="SKU-LOGI-MX3S",
            name="Chuot khong day Logitech MX Master 3S",
            description="Chuot van phong da thiet bi",
        ),
        "locknlock": _ensure_product(
            session,
            sku="SKU-LNL-500ML",
            name="Binh giu nhiet Lock&Lock 500ml",
            description="Binh giu nhiet inox 304",
        ),
        "xiaomi": _ensure_product(
            session,
            sku="SKU-MI-LAMP",
            name="Den ban hoc chong can Xiaomi",
            description="Den LED dieu chinh do sang",
        ),
    }

    addr_1 = {"recipient": "Nguyen Minh Anh", "city": "TP. Ho Chi Minh"}
    addr_2 = {"recipient": "Tran Quoc Bao", "city": "Ha Noi"}

    # 1. Delivered order without returns (ideal for order lookup + return eligibility tests)
    _ensure_order(
        session,
        order_number="ORD-2026-1001",
        user_id=customer_1.id,
        status=OrderStatus.DELIVERED,
        subtotal=Decimal("7070000.00"),
        discount_amount=Decimal("200000.00"),
        shipping_fee=Decimal("30000.00"),
        total_amount=Decimal("6900000.00"),
        placed_at=now - timedelta(days=3),
        delivered_at=now - timedelta(days=1),
        shipping_snapshot=addr_1,
        items_spec=[
            (products["sony"], 1, Decimal("6490000.00")),
            (products["anker"], 2, Decimal("290000.00")),
        ],
        payment_spec=("momo", PaymentMethod.E_WALLET, PaymentStatus.SUCCEEDED, Decimal("6900000.00"), now - timedelta(days=3)),
        shipment_spec=("GHN", "GHN20261001VN", ShipmentStatus.DELIVERED, now - timedelta(days=2), now - timedelta(days=1)),
    )

    # 2. Delivered order with a completed partial return & refund
    order_1002, items_1002, payment_1002 = _ensure_order(
        session,
        order_number="ORD-2026-1002",
        user_id=customer_1.id,
        status=OrderStatus.DELIVERED,
        subtotal=Decimal("1580000.00"),
        discount_amount=Decimal("0.00"),
        shipping_fee=Decimal("0.00"),
        total_amount=Decimal("1580000.00"),
        placed_at=now - timedelta(days=10),
        delivered_at=now - timedelta(days=7),
        shipping_snapshot=addr_1,
        items_spec=[(products["uniqlo"], 2, Decimal("790000.00"))],
        payment_spec=("vnpay", PaymentMethod.CARD, PaymentStatus.SUCCEEDED, Decimal("1580000.00"), now - timedelta(days=10)),
        shipment_spec=("GHTK", "GHTK20261002VN", ShipmentStatus.DELIVERED, now - timedelta(days=9), now - timedelta(days=7)),
    )
    if session.scalar(select(ReturnRequest).where(ReturnRequest.return_number == "RET-2026-2001")) is None:
        ret_2001 = ReturnRequest(
            id=_seed_id("return:RET-2026-2001"),
            return_number="RET-2026-2001",
            submission_request_id=_seed_id("submit-req:RET-2026-2001"),
            submission_fingerprint="seed-fp-ret-2001",
            order_id=order_1002.id,
            user_id=customer_1.id,
            status=ReturnStatus.COMPLETED,
            reason_code=ReturnReason.WRONG_ITEM,
            reason_note="Nhan sai size 1 ao khoac",
            return_method=ReturnMethod.PICKUP,
            pickup_address_snapshot=addr_1,
            decision_source=DecisionSource.MANUAL,
            decision_note="Da kiem tra va chap thuan hoan 1 ao",
            policy_version_ref="policy-v1",
            reviewed_by=admin_user.id,
            requested_at=now - timedelta(days=6),
            decided_at=now - timedelta(days=5),
            completed_at=now - timedelta(days=2),
        )
        session.add(ret_2001)
        session.flush()
        session.add(
            ReturnItem(
                id=_seed_id("return-item:RET-2026-2001"),
                return_request_id=ret_2001.id,
                order_item_id=items_1002[0].id,
                requested_quantity=1,
                approved_quantity=1,
                reason_code=ReturnReason.WRONG_ITEM,
                item_condition=ReturnItemCondition.UNOPENED,
            )
        )
        history_steps = (
            ("submitted", None, ReturnStatus.SUBMITTED, customer_1.id, StatusChangeSource.USER, 6),
            ("approved", ReturnStatus.SUBMITTED, ReturnStatus.APPROVED, admin_user.id, StatusChangeSource.STAFF, 5),
            ("received", ReturnStatus.APPROVED, ReturnStatus.ITEM_RECEIVED, admin_user.id, StatusChangeSource.STAFF, 3),
            ("completed", ReturnStatus.ITEM_RECEIVED, ReturnStatus.COMPLETED, admin_user.id, StatusChangeSource.SYSTEM, 2),
        )
        for step_key, from_st, to_st, actor_id, src, days_ago in history_steps:
            session.add(
                ReturnStatusHistory(
                    id=_seed_id(f"ret-hist:RET-2026-2001:{step_key}"),
                    return_request_id=ret_2001.id,
                    from_status=from_st,
                    to_status=to_st,
                    changed_by_user_id=actor_id,
                    idempotency_key=f"seed-ret-2001-{step_key}",
                    source=src,
                    changed_at=now - timedelta(days=days_ago),
                )
            )
        session.add(
            Shipment(
                id=_seed_id("shipment:return:RET-2026-2001"),
                order_id=None,
                return_request_id=ret_2001.id,
                direction=ShipmentDirection.RETURN,
                provider="GHN",
                tracking_number="RETGHN20262001",
                tracking_url="https://tracking.example/RETGHN20262001",
                status=ShipmentStatus.DELIVERED,
                shipped_at=now - timedelta(days=4),
                delivered_at=now - timedelta(days=3),
            )
        )
        session.add(
            Refund(
                id=_seed_id("refund:RET-2026-2001"),
                return_request_id=ret_2001.id,
                payment_id=payment_1002.id,
                provider_refund_id="REF-VNPAY-20262001",
                idempotency_key="seed-refund-ret-2001",
                amount=Decimal("790000.00"),
                currency="VND",
                status=RefundStatus.SUCCEEDED,
                initiated_at=now - timedelta(days=2, hours=2),
                completed_at=now - timedelta(days=2),
            )
        )

    # 3. In-transit order (most recently placed order for customer 1)
    _ensure_order(
        session,
        order_number="ORD-2026-1003",
        user_id=customer_1.id,
        status=OrderStatus.SHIPPED,
        subtotal=Decimal("2150000.00"),
        discount_amount=Decimal("0.00"),
        shipping_fee=Decimal("30000.00"),
        total_amount=Decimal("2180000.00"),
        placed_at=now - timedelta(days=1),
        delivered_at=None,
        shipping_snapshot=addr_1,
        items_spec=[(products["keychron"], 1, Decimal("2150000.00"))],
        payment_spec=("vietqr", PaymentMethod.BANK_TRANSFER, PaymentStatus.SUCCEEDED, Decimal("2180000.00"), now - timedelta(days=1)),
        shipment_spec=("Viettel Post", "VTP20261003VN", ShipmentStatus.IN_TRANSIT, now - timedelta(hours=18), None),
    )

    # 4. Cancelled order
    _ensure_order(
        session,
        order_number="ORD-2026-1004",
        user_id=customer_1.id,
        status=OrderStatus.CANCELLED,
        subtotal=Decimal("2290000.00"),
        discount_amount=Decimal("0.00"),
        shipping_fee=Decimal("0.00"),
        total_amount=Decimal("2290000.00"),
        placed_at=now - timedelta(days=20),
        delivered_at=None,
        shipping_snapshot=addr_1,
        items_spec=[(products["logitech"], 1, Decimal("2290000.00"))],
        payment_spec=("cod", PaymentMethod.COD, PaymentStatus.CANCELLED, Decimal("2290000.00"), None),
        shipment_spec=None,
    )

    # 5. Delivered order with an open return request + manual_review proposal
    order_1005, items_1005, _ = _ensure_order(
        session,
        order_number="ORD-2026-1005",
        user_id=customer_1.id,
        status=OrderStatus.DELIVERED,
        subtotal=Decimal("350000.00"),
        discount_amount=Decimal("0.00"),
        shipping_fee=Decimal("0.00"),
        total_amount=Decimal("350000.00"),
        placed_at=now - timedelta(days=18),
        delivered_at=now - timedelta(days=15),
        shipping_snapshot=addr_1,
        items_spec=[(products["locknlock"], 1, Decimal("350000.00"))],
        payment_spec=("momo", PaymentMethod.E_WALLET, PaymentStatus.SUCCEEDED, Decimal("350000.00"), now - timedelta(days=18)),
        shipment_spec=("GHN", "GHN20261005VN", ShipmentStatus.DELIVERED, now - timedelta(days=17), now - timedelta(days=15)),
    )
    if session.scalar(select(ReturnRequest).where(ReturnRequest.return_number == "RET-2026-2002")) is None:
        ret_2002 = ReturnRequest(
            id=_seed_id("return:RET-2026-2002"),
            return_number="RET-2026-2002",
            submission_request_id=_seed_id("submit-req:RET-2026-2002"),
            submission_fingerprint="seed-fp-ret-2002",
            order_id=order_1005.id,
            user_id=customer_1.id,
            status=ReturnStatus.SUBMITTED,
            reason_code=ReturnReason.DAMAGED,
            reason_note="Nap binh bi mop khi mo hop",
            return_method=ReturnMethod.DROP_OFF,
            pickup_address_snapshot=addr_1,
            requested_at=now - timedelta(hours=12),
        )
        session.add(ret_2002)
        session.flush()
        session.add(
            ReturnItem(
                id=_seed_id("return-item:RET-2026-2002"),
                return_request_id=ret_2002.id,
                order_item_id=items_1005[0].id,
                requested_quantity=1,
                approved_quantity=None,
                reason_code=ReturnReason.DAMAGED,
                item_condition=ReturnItemCondition.DAMAGED,
            )
        )
        session.add(
            ReturnStatusHistory(
                id=_seed_id("ret-hist:RET-2026-2002:submitted"),
                return_request_id=ret_2002.id,
                from_status=None,
                to_status=ReturnStatus.SUBMITTED,
                changed_by_user_id=customer_1.id,
                idempotency_key="seed-ret-2002-submitted",
                source=StatusChangeSource.USER,
                changed_at=now - timedelta(hours=12),
            )
        )
        session.add(
            ReturnDecisionProposal(
                id=_seed_id("proposal:RET-2026-2002"),
                return_request_id=ret_2002.id,
                evaluation_request_id=_seed_id("eval:RET-2026-2002"),
                status="completed",
                outcome="manual_review",
                assessment_message="Can nhan vien xem xet hinh anh san pham bi hu hong.",
                checks=[{"code": "order_found", "status": "pass"}],
                reason_codes=["STRUCTURED_RULES_UNAVAILABLE"],
                missing_fields=[],
                evidence_refs=[],
                policy_versions={},
                claim_facts={"order_number": "ORD-2026-1005", "reason_code": "damaged"},
                evaluated_order_facts=[{"order_number": "ORD-2026-1005"}],
                evaluated_data_fingerprint="seed-eval-fp-ret-2002",
                decision_engine_version="return-decision-v1",
                evaluated_at=now - timedelta(hours=12),
            )
        )

    # 6. Order owned by customer 2 (for user-scoping / isolation verification)
    _ensure_order(
        session,
        order_number="ORD-2026-9001",
        user_id=customer_2.id,
        status=OrderStatus.DELIVERED,
        subtotal=Decimal("890000.00"),
        discount_amount=Decimal("0.00"),
        shipping_fee=Decimal("0.00"),
        total_amount=Decimal("890000.00"),
        placed_at=now - timedelta(days=4),
        delivered_at=now - timedelta(days=2),
        shipping_snapshot=addr_2,
        items_spec=[(products["xiaomi"], 1, Decimal("890000.00"))],
        payment_spec=("momo", PaymentMethod.E_WALLET, PaymentStatus.SUCCEEDED, Decimal("890000.00"), now - timedelta(days=4)),
        shipment_spec=("GHTK", "GHTK20269001VN", ShipmentStatus.DELIVERED, now - timedelta(days=3), now - timedelta(days=2)),
    )

    session.flush()
    return {
        "customer_1_id": str(customer_1.id),
        "customer_2_id": str(customer_2.id),
        "admin_user_id": str(admin_user.id),
        "customer_1_orders": [
            "ORD-2026-1003",
            "ORD-2026-1001",
            "ORD-2026-1002",
            "ORD-2026-1005",
            "ORD-2026-1004",
        ],
        "customer_2_orders": ["ORD-2026-9001"],
        "open_return_request_id": str(_seed_id("return:RET-2026-2002")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize schema and seed sample order data.")
    parser.add_argument(
        "--skip-grant-reader",
        action="store_true",
        help="Skip granting SELECT privileges to the ORDER_READ_DATABASE_URL user.",
    )
    args = parser.parse_args(argv)

    load_dotenv(_PROJECT_ROOT / ".env")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured in the environment or .env.")

    engine = create_engine_from_url(database_url)
    try:
        init_db(engine)
        factory = create_session_factory(engine)
        with factory.begin() as session:
            summary = seed_sample_data(session)
            if not args.skip_grant_reader:
                order_read_url = os.getenv("ORDER_READ_DATABASE_URL")
                if order_read_url:
                    reader_username = make_url(order_read_url).username
                    if reader_username:
                        _grant_order_reader_select(session, reader_username)
    finally:
        engine.dispose()

    print("Seed completed successfully:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
