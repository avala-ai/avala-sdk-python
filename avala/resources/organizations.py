"""Organizations resource."""

from __future__ import annotations

from typing import Any, Dict

from avala._pagination import CursorPage
from avala._paths import encode_path_segment
from avala.resources._base import BaseAsyncResource, BaseSyncResource
from avala.types.organization import Invitation, Organization, OrganizationMember, Team, TeamMember

# Upper bound on pages walked by uid->slug lookups. Generous versus any
# real membership count, but finite so a malformed pagination chain
# cannot spin.
_MAX_LOOKUP_PAGES = 50


def _canonical_uuid(value: str) -> str:
    """Canonical lowercase-hyphenated form of ``value``, or it unchanged.

    Returned as-is when it does not parse, so a non-UUID identifier still
    compares equal to itself rather than being silently mangled.
    """
    import uuid as _uuid

    try:
        return str(_uuid.UUID(str(value)))
    except (ValueError, AttributeError, TypeError):
        return str(value)


class Organizations(BaseSyncResource):
    # ── Core CRUD ────────────────────────────────────────────

    def list(
        self, *, limit: int | None = None, cursor: str | None = None, page: int | str | None = None
    ) -> CursorPage[Organization]:
        """List organizations the caller belongs to.

        ``OrganizationViewSet`` uses ``CorePageNumberPagination``, so its
        ``next`` link carries ``?page=N`` — pass that back as ``page``, not
        ``cursor``. A page-number endpoint silently ignores ``?cursor=``, so
        sending it there returns page 1 again rather than erroring, which turns
        a paging loop into a spin. ``cursor`` is retained for callers that pass
        one deliberately.
        """
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        if page is not None:
            params["page"] = page
        return self._transport.request_page("/organizations/", Organization, params=params or None)

    def get(self, slug: str) -> Organization:
        data = self._transport.request("GET", f"/organizations/{encode_path_segment(slug, 'slug')}/")
        return Organization.model_validate(data)

    def slug_for_uid(self, organization_uid: str) -> str | None:
        """Current slug of an organization the caller belongs to, or None.

        Uids are stable and slugs are not, but the server addresses
        organizations by slug in several places (S3 prefixes, storage-config
        scoping), so callers holding a uid need the current translation. Walks
        pages rather than reading only the first: the list endpoint pages at 20
        and a caller in more orgs than that would otherwise get a silent None.

        ``None`` means one specific thing: the listing was walked successfully
        and this uid was not in it — i.e. the caller is not a member. Request
        failures **propagate**.

        This used to swallow every exception and return None, from when the only
        caller treated the result as advisory. Its caller now treats None as
        proof of non-membership and aborts the import with a membership error,
        so a 401, a 429 or a 5xx reported itself as "you are not a member of
        this organization" — pointing the user at permissions while the real
        problem was transient and retryable.
        """
        # Compare canonical UUIDs, not raw strings. The server accepts and
        # normalizes any valid spelling — uppercase, brace-wrapped, unhyphenated
        # — but returns the canonical lowercase form, so a raw `==` reports a
        # perfectly valid uid as non-membership and aborts the import before it
        # ever fetches the config.
        wanted = _canonical_uuid(organization_uid)

        next_page: str | None = None
        for _ in range(_MAX_LOOKUP_PAGES):
            # `page=`, not `cursor=` — this endpoint is page-number paginated
            # (see `list`). Feeding its `?page=N` back as `?cursor=N` is ignored
            # server-side, so the loop re-read page 1 until the cap and then
            # reported an existing membership as missing.
            result = self.list(page=next_page) if next_page else self.list()
            for org in result.items:
                if _canonical_uuid(org.uid) == wanted:
                    return org.slug
            next_page = result.next_cursor
            if not next_page:
                return None
        return None

    def create(
        self,
        *,
        name: str,
        description: str | None = None,
        logo: str | None = None,
        website: str | None = None,
        industry: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        visibility: str | None = None,
    ) -> Organization:
        payload: dict[str, Any] = {"name": name}
        if description is not None:
            payload["description"] = description
        if logo is not None:
            payload["logo"] = logo
        if website is not None:
            payload["website"] = website
        if industry is not None:
            payload["industry"] = industry
        if email is not None:
            payload["email"] = email
        if phone is not None:
            payload["phone"] = phone
        if visibility is not None:
            payload["visibility"] = visibility
        data = self._transport.request("POST", "/organizations/", json=payload)
        return Organization.model_validate(data)

    def update(
        self,
        slug: str,
        *,
        name: str | None = None,
        description: str | None = None,
        logo: str | None = None,
        website: str | None = None,
        handle: str | None = None,
        industry: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        visibility: str | None = None,
    ) -> Organization:
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if logo is not None:
            payload["logo"] = logo
        if website is not None:
            payload["website"] = website
        if handle is not None:
            payload["handle"] = handle
        if industry is not None:
            payload["industry"] = industry
        if email is not None:
            payload["email"] = email
        if phone is not None:
            payload["phone"] = phone
        if visibility is not None:
            payload["visibility"] = visibility
        data = self._transport.request("PATCH", f"/organizations/{encode_path_segment(slug, 'slug')}/", json=payload)
        return Organization.model_validate(data)

    def delete(self, slug: str) -> None:
        self._transport.request("DELETE", f"/organizations/{encode_path_segment(slug, 'slug')}/")

    def industry_choices(self) -> Dict[str, Any]:
        data = self._transport.request("GET", "/organizations/industry-choices/")
        return data  # type: ignore[no-any-return]

    # ── Members ──────────────────────────────────────────────

    def list_members(
        self,
        slug: str,
        *,
        search: str | None = None,
        role: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> CursorPage[OrganizationMember]:
        params: dict[str, Any] = {}
        if search is not None:
            params["search"] = search
        if role is not None:
            params["role"] = role
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/members/", OrganizationMember, params=params or None
        )

    def remove_member(self, slug: str, user_uid: str) -> None:
        self._transport.request(
            "DELETE",
            f"/organizations/{encode_path_segment(slug, 'slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/",
        )

    def update_member_role(self, slug: str, user_uid: str, *, role: str) -> None:
        self._transport.request(
            "PATCH",
            f"/organizations/{encode_path_segment(slug, 'slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/role/",
            json={"role": role},
        )

    def leave(self, slug: str) -> None:
        self._transport.request("POST", f"/organizations/{encode_path_segment(slug, 'slug')}/leave/")

    def transfer_ownership(self, slug: str, *, new_owner_uid: str) -> None:
        self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/transfer-ownership/",
            json={"new_owner_uid": new_owner_uid},
        )

    # ── Invitations ──────────────────────────────────────────

    def list_invitations(
        self, slug: str, *, limit: int | None = None, cursor: str | None = None
    ) -> CursorPage[Invitation]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/", Invitation, params=params or None
        )

    def create_invitation(self, slug: str, *, email: str, role: str | None = None) -> Invitation:
        payload: dict[str, Any] = {"email": email}
        if role is not None:
            payload["role"] = role
        data = self._transport.request(
            "POST", f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/", json=payload
        )
        return Invitation.model_validate(data)

    def resend_invitation(self, slug: str, invitation_uid: str) -> None:
        self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/{encode_path_segment(invitation_uid, 'invitation_uid')}/resend/",
        )

    def cancel_invitation(self, slug: str, invitation_uid: str) -> None:
        self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/{encode_path_segment(invitation_uid, 'invitation_uid')}/cancel/",
        )

    # ── Teams ────────────────────────────────────────────────

    def list_teams(self, slug: str, *, limit: int | None = None, cursor: str | None = None) -> CursorPage[Team]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/", Team, params=params or None
        )

    def create_team(self, slug: str, *, name: str, description: str | None = None, color: str | None = None) -> Team:
        payload: dict[str, Any] = {"name": name}
        if description is not None:
            payload["description"] = description
        if color is not None:
            payload["color"] = color
        data = self._transport.request(
            "POST", f"/organizations/{encode_path_segment(slug, 'slug')}/teams/", json=payload
        )
        return Team.model_validate(data)

    def get_team(self, slug: str, team_slug: str) -> Team:
        data = self._transport.request(
            "GET",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/",
        )
        return Team.model_validate(data)

    def update_team(
        self,
        slug: str,
        team_slug: str,
        *,
        name: str | None = None,
        description: str | None = None,
        color: str | None = None,
    ) -> Team:
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if color is not None:
            payload["color"] = color
        data = self._transport.request(
            "PATCH",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/",
            json=payload,
        )
        return Team.model_validate(data)

    def delete_team(self, slug: str, team_slug: str) -> None:
        self._transport.request(
            "DELETE",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/",
        )

    # ── Team Members ─────────────────────────────────────────

    def list_team_members(
        self, slug: str, team_slug: str, *, limit: int | None = None, cursor: str | None = None
    ) -> CursorPage[TeamMember]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/",
            TeamMember,
            params=params or None,
        )

    def add_team_member(self, slug: str, team_slug: str, *, user_uid: str, role: str | None = None) -> TeamMember:
        payload: dict[str, Any] = {"user_uid": user_uid}
        if role is not None:
            payload["role"] = role
        data = self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/",
            json=payload,
        )
        return TeamMember.model_validate(data)

    def remove_team_member(self, slug: str, team_slug: str, user_uid: str) -> None:
        self._transport.request(
            "DELETE",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/",
        )

    def update_team_member_role(self, slug: str, team_slug: str, user_uid: str, *, role: str) -> None:
        self._transport.request(
            "PATCH",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/role/",
            json={"role": role},
        )


class AsyncOrganizations(BaseAsyncResource):
    # ── Core CRUD ────────────────────────────────────────────

    async def list(self, *, limit: int | None = None, cursor: str | None = None) -> CursorPage[Organization]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return await self._transport.request_page("/organizations/", Organization, params=params or None)

    async def get(self, slug: str) -> Organization:
        data = await self._transport.request("GET", f"/organizations/{encode_path_segment(slug, 'slug')}/")
        return Organization.model_validate(data)

    async def create(
        self,
        *,
        name: str,
        description: str | None = None,
        logo: str | None = None,
        website: str | None = None,
        industry: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        visibility: str | None = None,
    ) -> Organization:
        payload: dict[str, Any] = {"name": name}
        if description is not None:
            payload["description"] = description
        if logo is not None:
            payload["logo"] = logo
        if website is not None:
            payload["website"] = website
        if industry is not None:
            payload["industry"] = industry
        if email is not None:
            payload["email"] = email
        if phone is not None:
            payload["phone"] = phone
        if visibility is not None:
            payload["visibility"] = visibility
        data = await self._transport.request("POST", "/organizations/", json=payload)
        return Organization.model_validate(data)

    async def update(
        self,
        slug: str,
        *,
        name: str | None = None,
        description: str | None = None,
        logo: str | None = None,
        website: str | None = None,
        handle: str | None = None,
        industry: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        visibility: str | None = None,
    ) -> Organization:
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if logo is not None:
            payload["logo"] = logo
        if website is not None:
            payload["website"] = website
        if handle is not None:
            payload["handle"] = handle
        if industry is not None:
            payload["industry"] = industry
        if email is not None:
            payload["email"] = email
        if phone is not None:
            payload["phone"] = phone
        if visibility is not None:
            payload["visibility"] = visibility
        data = await self._transport.request(
            "PATCH", f"/organizations/{encode_path_segment(slug, 'slug')}/", json=payload
        )
        return Organization.model_validate(data)

    async def delete(self, slug: str) -> None:
        await self._transport.request("DELETE", f"/organizations/{encode_path_segment(slug, 'slug')}/")

    async def industry_choices(self) -> Dict[str, Any]:
        data = await self._transport.request("GET", "/organizations/industry-choices/")
        return data  # type: ignore[no-any-return]

    # ── Members ──────────────────────────────────────────────

    async def list_members(
        self,
        slug: str,
        *,
        search: str | None = None,
        role: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> CursorPage[OrganizationMember]:
        params: dict[str, Any] = {}
        if search is not None:
            params["search"] = search
        if role is not None:
            params["role"] = role
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return await self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/members/", OrganizationMember, params=params or None
        )

    async def remove_member(self, slug: str, user_uid: str) -> None:
        await self._transport.request(
            "DELETE",
            f"/organizations/{encode_path_segment(slug, 'slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/",
        )

    async def update_member_role(self, slug: str, user_uid: str, *, role: str) -> None:
        await self._transport.request(
            "PATCH",
            f"/organizations/{encode_path_segment(slug, 'slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/role/",
            json={"role": role},
        )

    async def leave(self, slug: str) -> None:
        await self._transport.request("POST", f"/organizations/{encode_path_segment(slug, 'slug')}/leave/")

    async def transfer_ownership(self, slug: str, *, new_owner_uid: str) -> None:
        await self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/transfer-ownership/",
            json={"new_owner_uid": new_owner_uid},
        )

    # ── Invitations ──────────────────────────────────────────

    async def list_invitations(
        self, slug: str, *, limit: int | None = None, cursor: str | None = None
    ) -> CursorPage[Invitation]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return await self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/", Invitation, params=params or None
        )

    async def create_invitation(self, slug: str, *, email: str, role: str | None = None) -> Invitation:
        payload: dict[str, Any] = {"email": email}
        if role is not None:
            payload["role"] = role
        data = await self._transport.request(
            "POST", f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/", json=payload
        )
        return Invitation.model_validate(data)

    async def resend_invitation(self, slug: str, invitation_uid: str) -> None:
        await self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/{encode_path_segment(invitation_uid, 'invitation_uid')}/resend/",
        )

    async def cancel_invitation(self, slug: str, invitation_uid: str) -> None:
        await self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/invitations/{encode_path_segment(invitation_uid, 'invitation_uid')}/cancel/",
        )

    # ── Teams ────────────────────────────────────────────────

    async def list_teams(self, slug: str, *, limit: int | None = None, cursor: str | None = None) -> CursorPage[Team]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return await self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/", Team, params=params or None
        )

    async def create_team(
        self, slug: str, *, name: str, description: str | None = None, color: str | None = None
    ) -> Team:
        payload: dict[str, Any] = {"name": name}
        if description is not None:
            payload["description"] = description
        if color is not None:
            payload["color"] = color
        data = await self._transport.request(
            "POST", f"/organizations/{encode_path_segment(slug, 'slug')}/teams/", json=payload
        )
        return Team.model_validate(data)

    async def get_team(self, slug: str, team_slug: str) -> Team:
        data = await self._transport.request(
            "GET",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/",
        )
        return Team.model_validate(data)

    async def update_team(
        self,
        slug: str,
        team_slug: str,
        *,
        name: str | None = None,
        description: str | None = None,
        color: str | None = None,
    ) -> Team:
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if color is not None:
            payload["color"] = color
        data = await self._transport.request(
            "PATCH",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/",
            json=payload,
        )
        return Team.model_validate(data)

    async def delete_team(self, slug: str, team_slug: str) -> None:
        await self._transport.request(
            "DELETE",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/",
        )

    # ── Team Members ─────────────────────────────────────────

    async def list_team_members(
        self, slug: str, team_slug: str, *, limit: int | None = None, cursor: str | None = None
    ) -> CursorPage[TeamMember]:
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if cursor is not None:
            params["cursor"] = cursor
        return await self._transport.request_page(
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/",
            TeamMember,
            params=params or None,
        )

    async def add_team_member(self, slug: str, team_slug: str, *, user_uid: str, role: str | None = None) -> TeamMember:
        payload: dict[str, Any] = {"user_uid": user_uid}
        if role is not None:
            payload["role"] = role
        data = await self._transport.request(
            "POST",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/",
            json=payload,
        )
        return TeamMember.model_validate(data)

    async def remove_team_member(self, slug: str, team_slug: str, user_uid: str) -> None:
        await self._transport.request(
            "DELETE",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/",
        )

    async def update_team_member_role(self, slug: str, team_slug: str, user_uid: str, *, role: str) -> None:
        await self._transport.request(
            "PATCH",
            f"/organizations/{encode_path_segment(slug, 'slug')}/teams/{encode_path_segment(team_slug, 'team_slug')}/members/{encode_path_segment(user_uid, 'user_uid')}/role/",
            json={"role": role},
        )
